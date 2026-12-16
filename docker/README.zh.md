# `EvoInfer` 容器镜像说明

> English version: [README.md](README.md)

本目录明确区分以下几类用途的容器镜像：

1. **`Dockerfile.quickstart`（纯 CPU / 无 GPU）**：用于 5 秒跑通零卡 Mock EvoKernel 示例，或在无卡环境运行 CLI 工具（`scaffold`、`check`、`plan`、`progress`）。
2. **`Dockerfile.eval.example`（通用 NVIDIA GPU 模板）**：框架中立的 CUDA + PyTorch 模板，用于直接叠在任意站点推理镜像之上。
3. **`Dockerfile.sglang`（自包含 CUDA 13 + SGLang 0.5.23 生产 GPU 镜像）**：完整可复现的推理与离线评测镜像（内置 `torch 2.14.1+cu130`、`sglang 0.5.23`、`flashinfer 0.7.2` + 离线 cubin/JIT 缓存、`nvidia-cutlass-dsl 4.8.0`、`triton 3.8.0`、`tilelang 0.1.12` 与 `e2e_harness`），**无需挂载宿主机 Python 虚拟环境**。
4. **`Dockerfile.agent`（叠在 `Dockerfile.sglang` 之上的 KernelAgent 镜像）**：薄叠 Node.js、编码 Agent CLI（`claude` / `codex`）、`/usr/local/bin/hiker` 入口以及宿主机 UID/GID 对齐，与评测镜像 100% 共享底层算子栈（零版本错配）。

---

## 1. 纯 CPU 快速体验镜像（`Dockerfile.quickstart`）

预装 `EvoInfer`（`e2etool`）、全部通用 `skills/` 以及自包含的 `examples/quickstart-mock-hiker/` Mock 优化器。**不含 CUDA 或 GPU 驱动。**

```bash
# 在仓库根目录构建
docker build -f docker/Dockerfile.quickstart -t evoinf-evoinfer:quickstart .

# 一键端到端跑通零 GPU Mock EvoKernel 全流程
mkdir -p /tmp/e2e-docker-out
docker run --rm -v /tmp/e2e-docker-out:/work evoinf-evoinfer:quickstart

# 在容器内查看格式化流程进度
docker run --rm -v /tmp/e2e-docker-out:/work evoinf-evoinfer:quickstart \
  e2etool progress /work/quickstart/runs/demo-run
```

---

## 2. 生产 GPU 推理与评测镜像（`Dockerfile.eval.example`）

`Dockerfile.eval.example` 默认基于官方 NVIDIA CUDA + PyTorch 镜像（`nvcr.io/nvidia/pytorch:24.10-py3`），内置 `NVIDIA_VISIBLE_DEVICES=all`、`NVIDIA_DRIVER_CAPABILITIES=compute,utility` 以及 C++/CUDA 编译工具链（`build-essential`、`ninja-build`）。

### 方式 A（推荐）：直接叠在你已有的 GPU 推理镜像之上

```bash
docker build -f docker/Dockerfile.eval.example \
  --build-arg BASE_SERVING_IMAGE=<your-gpu-serving-image:tag> \
  -t e2e-opt-eval:local .
```

### 方式 B：基于默认 CUDA + PyTorch 镜像追加安装推理包

```bash
docker build -f docker/Dockerfile.eval.example \
  --build-arg EXTRA_PIP_PACKAGES="<your-serving-package>" \
  -t e2e-opt-eval:local .
```

### 验证容器内 GPU 与 CUDA 可用性

需宿主机已安装 NVIDIA Container Toolkit：

```bash
docker run --rm --gpus all --ipc host --shm-size 32g e2e-opt-eval:local \
  python3 -c "import torch; print('cuda:', torch.cuda.is_available(), 'devices:', torch.cuda.device_count())"
```

> **省盘技巧：** 若宿主机已有与基础推理镜像版本匹配的 Python 虚拟环境，也可以在启动评测容器时直接只读挂载该环境，无需重复打包多个数十 GB 的镜像。

---

## 3. 开箱即用的 SGLang 0.5.23 GPU 评测与 Agent 镜像（`Dockerfile.sglang` + `Dockerfile.agent`）

如需一步构建完整的 CUDA 13 + PyTorch 2.14 + SGLang 0.5.23 + FlashInfer 0.7.2（含离线 cubin / JIT 缓存）+ CUTLASS DSL 4.8.0 + Triton 3.8.0 + TileLang 0.1.12 自包含镜像（不依赖宿主机挂载 venv）：

```bash
# 1. 构建推理与离线评测镜像（用于 HIKER_EVAL_IMAGE 与 accept-site.json）
#    可按目标 GPU 架构调整 FLASHINFER_SM（如 sm80、sm89、sm90a、sm100a、sm103a 或留空 ""）
docker build -f docker/Dockerfile.sglang \
  --build-arg FLASHINFER_SM=sm103a \
  -t e2e-opt-sglang:0.5.23 .

# 2. 在其上薄叠 KernelAgent 镜像（用于 HIKER_AGENT_IMAGE，100% 复用底层 CUDA/算子层）
docker build -f docker/Dockerfile.agent \
  --build-arg BASE_IMAGE=e2e-opt-sglang:0.5.23 \
  --build-arg RUNTIME_UID="$(id -u)" \
  --build-arg RUNTIME_GID="$(id -g)" \
  -t e2e-opt-sglang-agent:0.5.23 .
```

断网（`--network none`）GPU 冒烟测试：

```bash
docker run --rm --network none --gpus all --ipc host --shm-size 32g e2e-opt-sglang:0.5.23 \
  python3 -c "import torch, sglang, flashinfer, cutlass, triton, tilelang, e2e_harness; \
              print('cuda:', torch.cuda.is_available(), 'gpus:', torch.cuda.device_count(), \
                    'sglang:', sglang.__version__, 'torch:', torch.__version__)"
```

---

## 4. 生产环境“宿主机控制器 + GPU 容器”架构

在**真实 GPU 调优**时，推荐**直接在 GPU 宿主机运行 `e2etool` 控制器**（宿主机可直接调用 `nvidia-smi`、宿主机 GPU 文件锁与 Docker daemon），由控制器/优化器按需拉起基于 `e2e-opt-eval:local`（或站点推理镜像）的 GPU 容器：

| 层级 | 运行位置 | GPU 权限 | 网络策略 |
|---|---|---|---|
| **控制器（`e2etool`）** | 直接跑在 GPU 宿主机 | 读 `nvidia-smi` 与宿主机卡锁 | 联网（调用编码 Agent API） |
| **推理与 E2E ABBA 容器** | GPU 容器（`--gpus all`） | 仅绑定分配到的卡 | 本地回环（`--network host`） |
| **离线算子评测容器** | GPU 容器（`--gpus ...`） | 仅绑定分配到的卡 | 离线隔离（`--network none`） |

---

## 5. Docker Compose 示例（`docker-compose.example.yml`）

```bash
# 1. 零 GPU Mock EvoKernel 快速体验（纯 CPU）
docker compose -f docker/docker-compose.example.yml run --rm quickstart

# 2. 在 controller 容器内生成并校验配置（容器内路径完全一致）
docker compose -f docker/docker-compose.example.yml run --rm controller \
  bash -lc "e2etool scaffold /work/experiment --force && e2etool check /work/experiment/campaign.json"

# 3. 在 gpu-eval 服务中验证真实 NVIDIA GPU / CUDA 可见性
docker compose -f docker/docker-compose.example.yml run --rm gpu-eval
```
