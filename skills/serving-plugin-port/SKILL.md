---
name: serving-plugin-port
description: Open-source guide for out-of-tree serving-framework model plugins — loading and launching cleanly, porting a model's stock forward without modifying the upstream engine (Workflow A), and integrating tuned operator and whole-layer kernels behind switchable fallbacks with CUDA-graph and memory discipline (Workflow B). Chinese copy: SKILL.zh.md.
---

# Serving Plugin: Stock-Forward Porting and Tuned-Kernel Integration

> Chinese version: [SKILL.zh.md](SKILL.zh.md)  
> Related skills: `kernel-task-tuning` (task construction & precision gates), `serving-plugin-testing` (E2E speed & accuracy).

## When to Use

Use this guide when building an out-of-tree model plugin for an inference engine (`discover`
and `capture`; see [Achievement](../../achievement/README.md) as a reference
implementation) or integrating judged-best operator and whole-layer kernels back into serving
(`integrate`).

### Placeholders Used in This Guide
- `<plugin>`: Out-of-tree model plugin repository.
- `<pkg>`: Python package name inside `<plugin>`.
- `<PREFIX>`: Environment-variable prefix for plugin switches (e.g., `MYMODEL_`).
- `<optimizer>`: Kernel optimizer workspace.
- `<experiment>`: External experiment configuration directory.
- `<lockdir>`: Shared host GPU lock directory.

---

## 1. Non-Negotiable Principles

1. **Never edit the upstream serving engine.** All model overrides, adapters, and vendored
   kernels stay inside `<plugin>`. Vendored kernel trees remain verbatim except for
   package-relative import rewrites.
2. **Per-operator switchability**: Every tuned operator or whole-layer role must be gated
   behind its own environment flag (default **OFF** for newly integrated experimental roles)
   so any kernel can be toggled or rolled back without editing model forward code.
3. **Locked GPU hygiene**: Every GPU execution (servers, tests, capture scripts) must acquire
   the shared host GPU locks (see §5).

---

## 2. Plugin Loading and the True Stock Baseline

Serving engines commonly expose two independent extension hooks:
1. **Model class override**: Export model subclasses matching upstream class names (for both
   the main model and any speculative draft model) so weight loading, quantization
   post-processing, KV pools, parallel metadata, and graph runners are inherited unchanged.
2. **Engine lifecycle entry points**: Optional hooks (allocator, graph-runner wrappers,
   speculative worker hooks) guarded by explicit plugin-selection environment variables.
3. **True stock baseline rule**: To measure an unmodified native baseline, disable **all**
   plugin entry points and unset external model package overrides. Running the plugin class
   with fused switches set to `0` tests route overhead only — it is **not** a true stock
   baseline.

### Container & Launch Hygiene
- Isolate per-plugin container `HOME` (or explicitly disable entry points and set
  `PYTHONPATH=<plugin>`) so multiple plugins never collide. Mount checkpoints read-only and
  isolate compile caches per comparison arm.
- Parameterize your launch script with `ROUTE=ours|stock`, `PORT`, `MAX_CONTEXT_LEN`,
  `MAX_BATCH_SIZE`, and `MEM_FRACTION`. Always pass environment variables explicitly into
  container exec commands and launch from the exact checkout under test.
- Watch server startup readiness (`/health_generate` or `/health`) with both silence and
  total watchdogs. Stop servers cleanly **by port** (`SIGTERM` → drain → `SIGKILL` → verify
  port closed) before releasing GPU locks.

---

## 3. Recommended Plugin Skeleton

- `config.py`: Validate checkpoint architecture constants (layer counts, attention variants
  per layer, dense vs sparse layers, head counts, page size, draft token count) and parallel
  group state at model load time.
- **Model subclass**:
  - Bind operators inside the **post-quantization, pre-graph-capture hook** (after weight
    post-processing finishes and before any forward or CUDA-graph capture), idempotently and
    collectively in identical order on every rank.
  - Perform any weight release or relayout during `load_weights` **before** the scheduler
    sizes the KV cache pool.
- `fused/__init__.py`: Maintain `ROLES`, `REGISTRY`, `OPERATORS`, and a policy object parsed
  once from environment variables (`<PREFIX>_FUSED=0` master off, `<PREFIX>_FUSED_<ROLE>=0`
  per-role off, `<PREFIX>_OP_<ROLE>=<name>`, `<PREFIX>_ROUTE_CHECK=1`,
  `<PREFIX>_CAPTURE_DIR`). Whole-layer roles bind first; rank-local roles automatically skip
  layers owned by a whole-layer operator.
- `ops/__init__.py`: Use instance-level `forward` overrides to preserve `isinstance` checks.
  An adapter's dispatch hook (e.g., `try_run(...)`) returns `None` whenever it declines a
  call, falling back cleanly to the original module forward.

---

## 4. Workflow A — Porting a Model's Stock Forward

**Goal:** With all fused slots empty, the plugin forward path is **token-identical to stock**
under concurrency-1 greedy decoding.

1. Read the serving engine's exact model forward for the target version and reproduce every
   forward mode (`EXTEND`/chunked prefill, `DECODE`, `TARGET_VERIFY`, `IDLE`) as well as
   carried cross-layer state (residuals, shared routing state, padded-row trims, final norm).
2. Implement `check_shape()` to fall back cleanly to stock on unsupported parallel layouts
   or runtime flags.
3. Run CPU unit tests (policy, registry, config, imports), then verify against a true stock
   server on concurrency-1 greedy prompts (identical outputs) and confirm route-check logs
   fire across every mode and captured graph width.
4. **Communication analysis**: Measure (do not guess) collective calls per rank and per phase
   to establish exact tensor contracts (for example, whether MoE returns a TP partial before
   reduce-scatter, and exactly which collectives belong to whole-layer fusion).
5. **Engine- and version-specific capture hooks**: Document the exact serving-engine version a
   plugin's debug/capture recorder targets. Because internal module `forward()` signatures,
   batch metadata fields, residual-stream carriers, and KV-pool attributes change across
   versions and engines, never blindly reuse an older capture hook on a different engine or
   version — let the capture agent inspect the live serving source and rewrite/adapt the hook
   (with `*args, **kwargs` passthrough, `getattr` fallbacks, and `try/except` around save
   callbacks so recorder failures never crash workers).

---

## 5. GPU Locks & Process Hygiene

- Acquire host file locks (`<lockdir>/gpu-N.lock`) all-or-nothing: release partial locks and
  retry on contention. Never hold locks idle, and confirm target GPU memory is < 1 GiB
  before launching a server.
- Stop servers by port, recorded PID, or container name and wait for port release before
  exiting the lock wrapper. Never use broad `pkill -f` patterns.
- Never edit a shell script while a background process is executing it (run a frozen copy).

---

## 6. Workflow B — Integrating a Tuned Operator or Whole-Layer Kernel

1. **Audit and select**: Choose the best **rule-compliant** authoritative submission from the
   optimizer ledger. Reject any submission that violates single-stream/stateless rules (such
   as cross-call software pipelining), fails edge widths/padding, or dropped passing upstream
   `block.*` winners when building a `layer` candidate (`inherited_seeds` audit).
2. **Vendor verbatim**: Copy into `<pkg>/fused/<family>/<name>/` (rewriting only sibling
   imports to package-relative) and add `VENDORED_FROM.txt` recording task ID, submission ID,
   commit SHA, geometric-mean speedup, per-file SHA-256, and memory/stream assumptions.
3. **Bind via adapter (forward-compute-only scope)**:
   - At bind time: reference post-processed engine weights (`.detach()` if needed), assert
     shapes, dtypes, contiguity, and scale layouts, and invoke `prepare` once collectively on
     every rank.
   - On the hot path: preserve the engine module's exact call signature and return contract;
     consume the framework's already-prepared forward metadata tensors unchanged (do **not**
     rewrite framework metadata planners or add redundant per-layer metadata recomputation
     inside custom `forward()` wrappers); return `None` (clean fallback) for unsupported modes,
     row counts, autotune dummy calls, dtypes, or non-contiguous tensors.
   - Rank-local ops preserve the engine's collectives; whole-layer ops execute their
     collectives in the exact same stream order and **must pass a collective-parity audit**
     before committing: inspect every collective call inside vendored `layer`/`route` code and
     never leave a generic `dist.all_reduce` / `dist.all_to_all_single` (NCCL `RING_LL`) on the
     hot path when the stock serving engine uses faster custom collectives (e.g. `k3_ar_fusion`,
     `all_reduce_low_sm`, `custom_all_reduce`, FlashInfer MNNVL `decode_cp_a2a_alltoall`). Bind
     the engine's native fast collective (or a verified faster fused collective) at every seam.
4. **Batch-size gating & CUDA-graph pre-compile**: Support minimum-width gating
   (`<PREFIX>_MIN_BS`) to fall back on tiny widths when needed; pre-compile every captured
   graph width eagerly with realistic inputs before CUDA-graph capture begins (never trigger
   first-time compilation inside graph capture).
5. **Weight-layout & memory discipline**: Disable evaluator-only duplicate weight copies; if
   relayout is used, allocate and release originals inside `load_weights` before KV pool
   sizing and verify bit-exact equivalence.
6. **Mandatory live server smoke check (< 10 minutes)**: **Never rely on offline unit tests
   alone to sign off integration.** Before committing or finishing `integrate`, launch the
   real full-layout serving process using the exact candidate `launch_argv`, verify the
   health endpoint returns `200`, serve real decode/verify requests, and confirm route
   counters show `served > 0` with zero bind-time exceptions (such as cross-module symbol
   mismatches or `@staticmethod` vs `@classmethod` adapter bugs that only surface when every
   rank binds live engine modules). Also confirm `<PREFIX>_ROUTE_CHECK=1` fires on every
   target layer and mode, CUDA-graph capture and replay succeed cleanly, peak device memory
   stays within budget, rollback (`OFF`) restores stock behavior cleanly, and a max-batch
   burst drains smoothly through smaller widths; then hand off to `serving-plugin-testing`.
