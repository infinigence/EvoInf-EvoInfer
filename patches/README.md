# Optional Upstream Patches

> 中文版：[README.zh.md](README.zh.md)

`EvoInfer` never requires editing external repositories directly inside this repo.
When an external optimizer needs optional capabilities for multi-GPU whole-layer tuning or
zero-duplication runtime sharing, we ship self-contained patches here so users can apply
them cleanly to their own external checkout.

## Available Patches

### `hiker/0001-multi-gpu-and-eval-env.patch`

Applies cleanly on top of upstream [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) `main` to add two reusable capabilities:

1. **Arbitrary multi-GPU evaluation and dev leases (`gpus >= 1`)**:
   - Reads `"gpus": N` from a custom op's `definition.json` (and `--gpus N` in `hiker gpu-run`).
   - Leases `N` GPUs atomically in `hiker-gpud` and quotes multi-device Docker `--gpus` flags (`"device=0,1,2,3"`).
   - Pairs directly with `harness/e2e_harness/hiker/bench_core.py` + `bundle.py` (built into this repository).
2. **Host-side read-only eval runtime mounts & environment**:
   - Supports `HIKER_EXTRA_RO_MOUNTS`, `HIKER_EVAL_PATH_PREPEND`, and `HIKER_EVAL_EXTRA_ENV` on the GPU daemon so offline (`--network none`) evaluation containers can reuse an existing host serving Python virtual environment read-only with zero extra container-image bloat.

### `hiker/0002-non-root-container-user-and-snapshot-copytree.patch`

Applies cleanly on top of `0001-multi-gpu-and-eval-env.patch` to add two operational safety fixes:

1. **Optional non-root containers (`HIKER_CONTAINER_USER=<uid>:<gid>`)**:
   - Supports running both agent workspace containers (`src/hiker/infra/container.py`) and offline eval containers (`src/hiker/gpu_runner/runner.py`) as `<uid>:<gid>` (with writable `/tmp/hiker-agent-home` / `/tmp/hiker-eval-home` for CLI session dirs, skills, and compiler/JIT caches) so runs do not leave root-owned files or caches on shared storage.
   - When `HIKER_CONTAINER_USER` is unset, preserves the exact upstream default user and `/root` layout.
2. **Full `task/` tree snapshot copy in `broker.checkout_snapshot()`**:
   - Replaces the single-file `cp task/manifest.json` copy with `shutil.copytree(task_dir / "task", snap / "task", dirs_exist_ok=True)` so custom task definitions carrying extra files under `task/` (such as `task/problem/` or custom harness specs) are never dropped during snapshot evaluation.

### How to Apply (in your external EvoKernel checkout)

```bash
git -C /path/to/your/EvoKernel checkout -b feat/multi-gpu-and-eval-env
git -C /path/to/your/EvoKernel apply /path/to/EvoInfer/patches/hiker/0001-multi-gpu-and-eval-env.patch
# Optional: also apply non-root container user + full task/ snapshot copytree fix
git -C /path/to/your/EvoKernel apply /path/to/EvoInfer/patches/hiker/0002-non-root-container-user-and-snapshot-copytree.patch
```

Then configure your external `campaign.json` to use the built-in adapter:
```json
{
  "optimizer": {
    "repo": "/path/to/your/EvoKernel",
    "kind": "hiker",
    "platforms": ["nvidia"],
    "managed_devices": true,
    "registration_paths": ["ops/"]
  }
}
```
