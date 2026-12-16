# Container Images for `EvoInfer`

> 中文版：[README.zh.md](README.zh.md)

This directory provides clearly separated container images:

1. **`Dockerfile.quickstart` (CPU-only / Zero-GPU)**: Runs the 5-second mock-EvoKernel demo or
   CLI tools (`scaffold`, `check`, `plan`, `progress`) without GPUs.
2. **`Dockerfile.eval.example` (Generic NVIDIA GPU template)**: Framework-agnostic CUDA + PyTorch
   template for layering on top of any site serving image.
3. **`Dockerfile.sglang` (Self-contained CUDA 13 + SGLang 0.5.23 GPU runtime)**: Complete,
   build-verified serving & offline evaluation image (`torch 2.14.1+cu130`, `sglang 0.5.23`,
   `flashinfer 0.7.2` + offline cubin/JIT cache, `nvidia-cutlass-dsl 4.8.0`, `triton 3.8.0`,
   `tilelang 0.1.12`, `e2e_harness`). Requires no host Python virtualenv mount.
4. **`Dockerfile.agent` (KernelAgent container on top of `Dockerfile.sglang`)**: Thin layer adding
   Node.js, coding-agent CLIs (`claude` / `codex`), `/usr/local/bin/hiker` shim, and host UID/GID
   alignment while sharing 100% of the evaluation image's CUDA/kernel layers (zero version drift).

---

## 1. CPU-Only Quickstart Image (`Dockerfile.quickstart`)

Pre-installs `EvoInfer` (`e2etool`), all generic `skills/`, and the self-contained
`examples/quickstart-mock-hiker/` mock optimizer. **Contains no CUDA or GPU drivers.**

```bash
# Build from the repository root
docker build -f docker/Dockerfile.quickstart -t evoinf-evoinfer:quickstart .

# Run the complete zero-GPU mock-EvoKernel flow end to end
mkdir -p /tmp/e2e-docker-out
docker run --rm -v /tmp/e2e-docker-out:/work evoinf-evoinfer:quickstart

# Inspect the formatted flow summary from inside the container
docker run --rm -v /tmp/e2e-docker-out:/work evoinf-evoinfer:quickstart \
  e2etool progress /work/quickstart/runs/demo-run
```

---

## 2. Production GPU Serving & Evaluation Image (`Dockerfile.eval.example`)

By default, `Dockerfile.eval.example` builds on an official NVIDIA CUDA + PyTorch image
(`nvcr.io/nvidia/pytorch:24.10-py3`) with `NVIDIA_VISIBLE_DEVICES=all`,
`NVIDIA_DRIVER_CAPABILITIES=compute,utility`, and C++/CUDA build tools (`build-essential`,
`ninja-build`).

### Option A (Recommended): Layer on Top of Your Existing GPU Serving Image

```bash
docker build -f docker/Dockerfile.eval.example \
  --build-arg BASE_SERVING_IMAGE=<your-gpu-serving-image:tag> \
  -t e2e-opt-eval:local .
```

### Option B: Build From the Default CUDA + PyTorch Base

```bash
docker build -f docker/Dockerfile.eval.example \
  --build-arg EXTRA_PIP_PACKAGES="<your-serving-package>" \
  -t e2e-opt-eval:local .
```

### Verify GPU & CUDA Access

Requires the NVIDIA Container Toolkit on the host:

```bash
docker run --rm --gpus all --ipc host --shm-size 32g e2e-opt-eval:local \
  python3 -c "import torch; print('cuda:', torch.cuda.is_available(), 'devices:', torch.cuda.device_count())"
```

> **Storage tip:** If your host already has a serving Python virtual environment matching
> your base serving image, you can mount that runtime read-only into evaluation containers
> instead of building duplicate multi-GB images.

---

## 3. Ready-to-Build SGLang 0.5.23 GPU Eval & Agent Images (`Dockerfile.sglang` + `Dockerfile.agent`)

If you want a complete, self-contained CUDA 13 + PyTorch 2.14 + SGLang 0.5.23 + FlashInfer 0.7.2
(+ pre-baked offline cubin/JIT cache) + CUTLASS DSL 4.8.0 + Triton 3.8.0 + TileLang 0.1.12 image
with zero host virtualenv dependency:

```bash
# 1. Build the serving & offline evaluation image (used for HIKER_EVAL_IMAGE and accept-site.json)
#    Override FLASHINFER_SM for your target GPU arch (e.g. sm80, sm89, sm90a, sm100a, sm103a, or "").
docker build -f docker/Dockerfile.sglang \
  --build-arg FLASHINFER_SM=sm103a \
  -t e2e-opt-sglang:0.5.23 .

# 2. Build the thin KernelAgent image on top (used for HIKER_AGENT_IMAGE, shares all base layers)
docker build -f docker/Dockerfile.agent \
  --build-arg BASE_IMAGE=e2e-opt-sglang:0.5.23 \
  --build-arg RUNTIME_UID="$(id -u)" \
  --build-arg RUNTIME_GID="$(id -g)" \
  -t e2e-opt-sglang-agent:0.5.23 .
```

Offline GPU smoke test (`--network none`):

```bash
docker run --rm --network none --gpus all --ipc host --shm-size 32g e2e-opt-sglang:0.5.23 \
  python3 -c "import torch, sglang, flashinfer, cutlass, triton, tilelang, e2e_harness; \
              print('cuda:', torch.cuda.is_available(), 'gpus:', torch.cuda.device_count(), \
                    'sglang:', sglang.__version__, 'torch:', torch.__version__)"
```

---

## 4. Production Host + Container Architecture

For **real GPU campaigns**, run the `e2etool` controller **directly on the GPU host** (where
`nvidia-smi`, host GPU locks, and the Docker daemon are natively accessible), and let the
controller / optimizer launch GPU containers from `e2e-opt-eval:local` (or your site serving
image):

| Layer | Where It Runs | GPU Access | Network |
|---|---|---|---|
| **Controller (`e2etool`)** | GPU host directly | Reads `nvidia-smi` & host locks | Enabled (coding-agent API) |
| **Serving & E2E ABBA container** | GPU container (`--gpus all`) | Assigned GPUs only | Localhost (`--network host`) |
| **Offline Kernel Eval container** | GPU container (`--gpus ...`) | Assigned GPUs only | Offline (`--network none`) |

---

## 5. Docker Compose Examples (`docker-compose.example.yml`)

```bash
# 1. Zero-GPU mock-EvoKernel quickstart (CPU-only)
docker compose -f docker/docker-compose.example.yml run --rm quickstart

# 2. Scaffold & validate an experiment INSIDE the controller container (paths stay consistent)
docker compose -f docker/docker-compose.example.yml run --rm controller \
  bash -lc "e2etool scaffold /work/experiment --force && e2etool check /work/experiment/campaign.json"

# 3. Verify real NVIDIA GPU visibility in the GPU eval service
docker compose -f docker/docker-compose.example.yml run --rm gpu-eval
```
