# 可选上游补丁集（`patches/`）

> English version: [README.md](README.md)

`EvoInfer` 本身保持完全独立，不直接改动外部优化器仓库。当外部优化器需要多卡整层评测或零拷贝只读环境共享等通用扩展能力时，本目录以标准补丁文件形式提供，供用户按需应用到自己的外部仓库中。

## 补丁列表

### `hiker/0001-multi-gpu-and-eval-env.patch`

可直接应用在上游 [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) `main` 分支之上，提供两项通用增强：

1. **任意多卡评测与开发态 GPU 租约（`gpus >= 1`）**：
   - 从自定义算子的 `definition.json` 读取 `"gpus": N`（以及 `hiker gpu-run --gpus N`）。
   - 在 `hiker-gpud` 中原子租借 `N` 张卡，并修复多卡 Docker `--gpus '"device=0,1,2,3"'` 参数引用。
   - 与本仓库内置的 `harness/e2e_harness/hiker/bench_core.py` + `bundle.py` 无缝配合。
2. **宿主机侧只读评测环境挂载与环境变量透传**：
   - 在 GPU 守护进程侧支持 `HIKER_EXTRA_RO_MOUNTS`、`HIKER_EVAL_PATH_PREPEND` 与 `HIKER_EVAL_EXTRA_ENV`，让离线评测容器（`--network none`）直接只读复用宿主机推理虚拟环境，零镜像膨胀且保证评测与服务环境二进制完全一致。

### `hiker/0002-non-root-container-user-and-snapshot-copytree.patch`

可直接顺序应用在 `0001-multi-gpu-and-eval-env.patch` 之上，补充两项工程安全修复：

1. **可选非 Root 容器运行（`HIKER_CONTAINER_USER=<uid>:<gid>`）**：
   - 支持 agent 工作容器（`src/hiker/infra/container.py`）与离线评测容器（`src/hiker/gpu_runner/runner.py`）以指定 `<uid>:<gid>` 运行，并自动将 CLI 会话目录、技能挂载与编译/JIT 缓存切换到可写的 `/tmp/hiker-agent-home` / `/tmp/hiker-eval-home`，避免在共享存储上遗留 root 属主文件与权限冲突。
   - 未设置 `HIKER_CONTAINER_USER` 时完全保持上游默认用户与 `/root` 布局不变。
2. **修复 `broker.checkout_snapshot()` 丢文件问题**：
   - 将原本仅复制单个 `task/manifest.json` 的逻辑改为 `shutil.copytree(task_dir / "task", snap / "task", dirs_exist_ok=True)`，确保自定义任务包在 `task/` 下附带的全部评测文件不会在快照评测时丢失。

### 应用方式（在你自己的外部 EvoKernel 目录中执行）

```bash
git -C /path/to/your/EvoKernel checkout -b feat/multi-gpu-and-eval-env
git -C /path/to/your/EvoKernel apply /path/to/EvoInfer/patches/hiker/0001-multi-gpu-and-eval-env.patch
# 可选：继续应用非 root 容器与完整 task/ 快照复制修复
git -C /path/to/your/EvoKernel apply /path/to/EvoInfer/patches/hiker/0002-non-root-container-user-and-snapshot-copytree.patch
```

随后在你的外部 `campaign.json` 中直接使用内置 `hiker` 适配器即可：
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
