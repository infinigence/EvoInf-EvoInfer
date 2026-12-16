# Developer Guide: Stage Protocol, Extensions & Skills

> 中文版：[DEVELOPER.zh.md](DEVELOPER.zh.md)

This guide is for integrators and plugin authors extending EvoInfer with custom hardware, custom kernel optimizers, or deterministic stage adapters. For day-to-day campaign configuration see [CONFIGURATION.md](CONFIGURATION.md); for E2E acceptance see [QUALITY-SPEC.md](QUALITY-SPEC.md).

---

## 1. Stage Request / Result Protocol

All paths in a stage request are resolved to absolute paths by the controller. `agent.argv` or `agent.stage_commands[stage]` receives the request and atomically writes JSON to `output_path` before exit. Stdout/stderr are logs (`agent.log`), not the result protocol; failures are recorded in `failure.json`. Full schema checks live in `harness/e2e_harness/evidence.py`, and stage prompt builders live in `harness/e2e_harness/agent.py`.

### Gateway / Auth Retry (Does Not Spend `budget.attempts`)

If an agent exits without writing `result.json` and the last 8 KiB of `agent.log` matches `agent.gateway_errors` (default: `API Error: 401/403/429`, `Failed to authenticate`, `Usage Policy`, `status 401/403/429`), the controller backs off starting at `budget.gateway_backoff_seconds` (default `60`, doubling up to `1800`) and retries the same attempt up to `budget.gateway_retries` times (default `6`) without consuming `budget.attempts`.

### Decomposition & Job Graph

- **Strategy (`blocks`)**: Each `block` is a rank-local decoder module (measured on rank 0; collectives remain in the framework).
  - `discover` emits `block_plan` (`schema_version=1`, `blocks=[{id, operations, engine_binding, supported, reason, source_refs, gpus, task_ids}]`), `speculation`, `deployment_contract`, and `capabilities` (`layer` + declared routes).
  - `baseline` emits `block_shares` and `share_evidence`. The controller selects up to `selection.max_blocks` blocks with share ≥ `selection.min_e2e_share`, then composes into `layer` (or per-family `layer.<variant>` when `parallel[].layer_variants` is set) and any declared `parallel[].routes`.
  - **Dynamic multi-round track switching** (`reprofile` / `serving_opt`) is disabled by default (`budget.serving_opt_enabled=false`, `budget.reprofile_between_rounds=false`).
- **Key `request.json` fields**: `run_id`, `job_id`, `attempt_id`, `config_id`, `config`, `parallel`, `matrix`, `block_plan`, `block_id` / `route_id`, `workspace`, `optimizer_workspace`, `baseline_workspace`, `dependencies`, `feedback`, `capabilities`, `task_contracts`, `deployment_contract`, `comparison_ids`, `gpu_ids`, `managed_gpus`, `device_environment`, `container_device_argv`, `resource_id`, `timeout_seconds`, `skills`, `skills_manifest`, `request_path`, `prompt_path`, `output_path`, `log_path`, `cleanup_manifest`.
- **Common `result.json` fields**:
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
  Use `status: "failed"` with `reason` on failure. Missing fields, NaN values, empty artifacts, stale attempt IDs, or hash mismatches are rejected and fed back to the next attempt.

### Stage-Specific Output Summary

| Stage | Required Outputs |
|---|---|
| `discover` | `block_plan`, `speculation`, `deployment_contract`, `capabilities` (`layer` + routes) |
| `baseline` | `block_shares`, `share_evidence`, `measurements` (`case_id`, `comparison_id`, `quality_passed`, `samples`) |
| `capture` | `captures` (covering every matrix case & tuned `block_id`), `task_contracts[key]` (`task_id`, `benchmarks_sha`, `precision_contract`, `workload_ids`, `coverage_case_ids`, `engine_binding`, `task_md`, `agents_md`, `agents_slots`, `recipe_evidence`: `precision`, `workload`, `dump`, `smoke`, `noise`, `baseline_table`) |
| `block` / `layer` / `route` | Optimizer-defined `evaluations` + `kernel_exports` (optimization stays inside `forward()` compute and intra-layer collectives). When `gates.require_layer_seed_inheritance=true` (default) and `request.seeds` is non-empty, `layer` must also report `inherited_seeds` (`status` in `"inherited"`, `"superseded"`, `"rejected"` — the latter two require a non-empty `reason`; a pre-filled `inherited_seeds.template.json` is staged automatically). |
| `integrate` | `correctness_passed`, `candidate_commit`, `routes`, `launch_argv`, `rollback_argv` |
| `round` | `correctness_passed`, `rounds` (`case_id`, `verify_ms`, `draft_ms`, `accept_ms`, `state_commit_ms`, `round_ms`, `accepted_tokens`) |
| `e2e` | Matched interleaved `ABBA` / `BAAB` `baseline_samples` & `candidate_samples` per case (`output_tokens`, `elapsed_s`, `throughput`, `ttft_p99_ms`, `tpot_p99_ms`, `peak_memory_gb`, `error_rate`, `fallback_rate`, `route_hits`, optional `round_ms`, `accept_len`) and `quality_passed`. Unmeasured optional fields must be `null`, never `0`. |
| `reprofile` / `serving_opt` *(opt-in)* | `reprofile`: closed `step_breakdown` (≤5% closure error), updated `block_shares`, `share_evidence`. `serving_opt`: `correctness_passed`, `candidate_commit`, guarded `changes`, in-session `serving_ab`, `launch_argv`, `rollback_argv`. |

### Readiness Barrier (`startup-check`)

`python3 harness/run.py startup-check <campaign.json> --run-dir <dir> --task <id>` verifies skill staging, cell launch, runtime/evaluator readiness, and clean SIGTERM teardown without running `baseline`, `capture`, search, `integrate`, or `e2e`.

---

## 2. Extending Hardware, Optimizers & Backends

The three adaptation axes are independently replaceable (source: `harness/e2e_harness/extensions.py`, built-in EvoKernel backend: `harness/e2e_harness/hiker/`):

| Axis | Configuration / Interface | Built-In Implementations |
|---|---|---|
| **Model / Stage** | `agent.stage_commands` or custom `AgentBackend` passed to `Controller(..., backend=...)` | Default coding agent auto-adapts models |
| **Hardware** | `hardware.kind`: `"nvidia"`, `"command"`, or `"plugin:/abs/file.py:Factory"` | `nvidia`, `command` |
| **Kernel Optimizer** | `optimizer.kind` (required): `"hiker"`, `"generic"`, or `"plugin:/abs/file.py:Factory"` | `hiker` ([EvoInf-EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)), `generic` |

### Command-Based Hardware Adapter (No Python Plugin Needed)

Set `hardware.kind = "command"` with an inventory command that prints `{"devices": [{"id": "device0", "available": true, "busy_pids": []}]}` (`available` and `busy_pids` are mandatory; command failures block scheduling rather than assuming devices are idle):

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

- `optimizer.managed_devices=false`: controller holds physical device locks in `gpu_pool.lock_dirs`; the optimizer must not re-acquire them.
- `optimizer.managed_devices=true`: controller holds a reservation while the optimizer's own GPU daemon/runner manages leases.

### Native Python Plugins

- **Hardware plugin** (`hardware.kind = "plugin:/abs/platform.py:Hardware"`):
  ```python
  class Hardware:
      name = "your-platform"
      def __init__(self, config): self.config = config
      def inventory(self): ...                        # list of verified device dicts
      def environment(self, ids, managed=False): ...  # dict[str, str]
      def container_args(self, ids): ...              # list[str]
      def instructions(self): ...                     # str
  ```
- **Optimizer plugin** (`optimizer.kind = "plugin:/abs/kernel_agent.py:Optimizer"`):
  ```python
  class Optimizer:
      name = "your-tool"
      managed_gpus = False
      registration_paths = ("src/tasks/",)            # allowed repo prefixes during capture
      def __init__(self, config): self.config = config
      def request_fields(self): ...                   # extra fields merged into request.json
      def check_platform(self, hardware): ...
      def instructions(self): ...
      def result_contract(self): ...
      def validate(self, result, request, base): ...
      def result_collectors(self): ...                # optional: {kind: collect(campaign)}
      def startup_check(self, config, run_dir, tasks): ...  # optional
  ```

### Generic Authoritative Receipt (`optimizer.kind = "generic"`)

A `generic` tuning stage returns `evaluations = [{"task_id": ..., "receipt": {"path": ..., "sha256": ...}}]` and `kernel_exports`. Each receipt must contain `schema_version=1`, `source="authoritative"`, `task_id`, `submission_id`, `benchmarks_sha`, `precision_sha`, `workload_results` (`workload_id`, `passed`, `baseline_ms`, `kernel_ms`), and `exports` whose SHA-256 digests match `kernel_exports`. Stages listed in `optimizer.unconfirmed_stages` (default `[]`) may omit `evaluations` if `best.verdict` starts with `"unconfirmed"` (still verified later by `integrate` and `e2e`).

---

## 3. Skill Freezing & Read-Only Cell Delivery

Skills are configured in `campaign.json` (`skills.cell` for tuning cells, `skills.task_build.{task,precision,workload,dump}` for stage agents) and are completely decoupled from `optimizer.kind`:

1. Before acquiring GPUs, the controller resolves every skill path (`SKILL.md` default entrypoint or explicit `entrypoint`), rejects symlinks/special files, enforces `skills.max_bytes`, and freezes an immutable SHA-256 snapshot in `<run>/snapshots/skills/manifest.json` bound to `identity.json`.
2. Role routing:
   - `discover` / `baseline` / `capture` → `task`, `precision`, `workload`, `dump`
   - `block` / `layer` / `route` → `cell`
   - `integrate` → `cell` + `precision`
   - `round` / `e2e` → `precision`
3. Every stage receives `request.skills` and `E2ETOOL_SKILLS_MANIFEST` and returns `skill_receipt = {id: sha256}`. Tuning cells additionally return per-task `cell_skill_receipts = [{task_id, manifest: {path, sha256}}]`.
4. **Tool-agnostic staging CLI** (no Docker/GPU required):
   ```bash
   python3 harness/run.py stage-skills /abs/attempt/skills.json \
     --cell-dir /abs/other-agent-cell --visible-root /agent/work
   ```
   For built-in `hiker`, `harness/e2e_harness/hiker/cell.py` stages frozen skills read-only into `.agent-home/claude/skills/<id>/` and also stages upstream `block.*` winner seeds + `inherited_seeds.template.json` for `layer`.

### Capture Evidence Requirements

Every frozen task in `capture` must provide `{path, sha256}` entries under `recipe_evidence`:
- `precision`: trusted reference/checker, tolerance contract, negative controls, baseline check.
- `workload`: full matrix case → workload mapping, actual M/padding/lengths/skew/rank coverage.
- `dump`: real request forward source, capture hooks, per-tensor manifest & hashes, replay verification.
- Plus `smoke`, `noise`, and `baseline_table`.
