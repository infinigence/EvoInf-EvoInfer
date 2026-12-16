# Running the plugins

English | [中文](RUNNING.zh-CN.md)

This guide covers installing and launching the **Achievement** plugins, sending requests, running tests and reproducing
benchmarks. Per-plugin launch commands, pinned flags, switches and performance numbers live in each plugin's README
under `models/sglang/`; see [architecture](ARCHITECTURE.md) for the shared plugin pattern.

## Requirements

- One node of 8x NVIDIA SM103 GPUs (NV-GLM-5.3-DP4TP4 uses four of them), CUDA, Python 3.12.
- An SGLang 0.5.23 environment (the only supported version, for all three plugins). The plugins need no package
  beyond SGLang's own dependencies; the Kimi-K3 launcher passes `--load-format fastsafetensors` (requires
  `fastsafetensors`, pre-installed in `docker/Dockerfile.sglang`), and the CPU test suite requires `pytest`.
- The checkpoints: `GLM-5.3-NVFP4` (ModelOpt mixed NVFP4), `Kimi-K3` and its DSPARK draft `Kimi-K3-DSpark`. Pass their
  local directories via `MODEL_PATH` (and `DRAFT_MODEL_PATH` for Kimi-K3).

## 1. Install the plugins

Install the `achievement/` package into the SGLang environment (from `achievement/`, or pass `./achievement` from the repository root), which makes `models/sglang/*` importable and registers the three
`sglang.srt.plugins` entry points declared in `pyproject.toml`:

```bash
# python3 = the SGLang environment's interpreter
python3 -m pip install --no-deps --no-build-isolation -e .

# Or, if the SGLang venv was created with uv and has no pip module:
uv pip install --python "$(which python3)" --no-deps --no-build-isolation -e .
```

Use that environment's own `python3 -m pip`, not a bare `pip`: a `pip` on PATH may belong to another interpreter, and
the plugin then lands where SGLang cannot see it.

A server loads exactly one plugin, chosen by two environment variables (the launchers set both):

| plugin | `SGLANG_EXTERNAL_MODEL_PACKAGE` | `SGLANG_PLUGINS` |
|---|---|---|
| NV-GLM-5.3-TP8 | `nv_glm53_tp8.model` | `nv_glm53_tp8` |
| NV-GLM-5.3-DP4TP4 | `nv_glm53_dp4tp4.model` | `none` |
| NV-Kimi-K3-TP8DCP8EP8 | `nv_kimik3_tp8dcp8ep8.model` | `nv_kimik3_tp8dcp8ep8` |
| stock SGLang | unset | `none` |

`SGLANG_PLUGINS` is a whitelist. A truly stock server needs `SGLANG_PLUGINS=none` **and** no
`SGLANG_EXTERNAL_MODEL_PACKAGE`; `ROUTE=stock` in the launchers does both.

## 2. Launch a server (SGLang 0.5.23)

Every launcher takes `ROUTE=ours|stock`, so one script gives the A/B with identical flags, plus common environment
variables `PORT` (default 30000), `MML` (context length, default 131072), `OVERLAP_ARG` and `GRAMMAR_ARG`.

For each plugin's launch command, pinned SGLang flags, switches and diagnostics, see its README:

| plugin | launcher | plugin README |
|---|---|---|
| NV-GLM-5.3-TP8 | `scripts/nv_glm53_tp8/launch.sh` | [models/sglang/nv_glm53_tp8/README.md](../models/sglang/nv_glm53_tp8/README.md) |
| NV-GLM-5.3-DP4TP4 | `scripts/nv_glm53_dp4tp4/launch.sh` | [models/sglang/nv_glm53_dp4tp4/README.md](../models/sglang/nv_glm53_dp4tp4/README.md) |
| NV-Kimi-K3-TP8DCP8EP8 | `scripts/nv_kimik3_tp8dcp8ep8/launch.sh` | [models/sglang/nv_kimik3_tp8dcp8ep8/README.md](../models/sglang/nv_kimik3_tp8dcp8ep8/README.md) |

**A PD decode node.** Append `--disaggregation-mode decode` plus a transfer backend to the NV-GLM-5.3-DP4TP4 or
NV-Kimi-K3-TP8DCP8EP8 launcher, and run it with `GRAMMAR_ARG=` (with a grammar backend, 0.5.23 deadlocks there; stock
too). `--disaggregation-transfer-backend fake` tests the decode node alone; for NV-GLM-5.3-DP4TP4 also set
`GLM53_FAKEPD_FILL_INDEX=1`. On a decode node the decode-only weight layouts switch on by themselves. A real
1-prefill-1-decode pair on one host (mooncake over RDMA, pinned HCAs, SGLang's mini LB in front) is driven by
`scripts/bench/pd1p1d_glm53_dp4tp4.sh`.

**Common switches.** `GLM53_FUSED=0` / `K3_FUSED=0` keep the plugin's model classes but run SGLang's forward
everywhere; `GLM53_ROUTE_CHECK=1` / `K3_ROUTE_CHECK=1` log every operator's first call.

## 3. Send a request

The server is SGLang's own, with SGLang's OpenAI-compatible API:

```bash
curl -s http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glm-5.3-nvfp4",
    "messages": [
      {
        "role": "user",
        "content": "Explain speculative decoding in two sentences."
      }
    ],
    "max_tokens": 4096,
    "temperature": 1.0,
    "top_p": 0.95
  }'
```

`model` is the name the launcher served (`glm-5.3-nvfp4`, `glm-5.3`, `kimi-k3`). Both models think first: the chain
of thought comes back in `reasoning_content` and the answer in `content`, so give `max_tokens` room for both -- with
512 the whole budget goes to reasoning and `content` is empty.

Stop a server by its port only, never by a broader pattern:

```bash
pkill -u $(id -u) -f "[s]glang.launch_server.*--port 30000"

# If the port is still open a minute later
# (a server can hang in SGLang's SIGTERM drain), force it:
pkill -9 -u $(id -u) -f "[s]glang.launch_server.*--port 30000"
pkill -9 -u $(id -u) -f "^sglang::"
```

The second `pkill -9` also catches the server's `sglang::` worker processes; run it only when no other SGLang server
of yours is running.

## 4. On the NVIDIA host: containers and wrappers

Every result was produced in these containers. Each `scripts/exec*.sh` wrapper runs a command in its container with
`achievement/` as the working directory and `models/sglang` + `achievement/` on PYTHONPATH.

| SGLang | container | wrapper | launchers |
|---|---|---|---|
| 0.5.23 | `evoinf-evoinfer-sglang` (made by `scripts/container.sh`; override via `CONTAINER`) | `scripts/exec.sh` | `scripts/<plugin>/launch.sh` |
| 0.5.23, real PD | `evoinf-evoinfer-sglang-pd` (`scripts/container_pd.sh`: the same plus RDMA devices; override via `CONTAINER`) | `scripts/exec_pd.sh` | `scripts/nv_glm53_dp4tp4/launch.sh` |
| 0.5.23, benchmark clients | `evoinf-evoinfer-sglang` with `HOME` overridden by `CLIENT_HOME` | `scripts/exec_client.sh`, `scripts/exec_client_k3.sh` | -- (clients only) |

GPU-locked drivers (`scripts/lock*_run.sh`) default to `LOCKDIR=/tmp/gpu-locks`; set `LOCKDIR` if your host uses a
shared lock directory.

```bash
# NV-GLM-5.3-TP8, ours and stock with identical flags (SGLang 0.5.23)
scripts/exec.sh env \
  MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
  ROUTE=ours K=4 PORT=31100 \
  scripts/nv_glm53_tp8/launch.sh

scripts/exec.sh env \
  MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
  ROUTE=stock K=4 PORT=31100 \
  scripts/nv_glm53_tp8/launch.sh

# NV-GLM-5.3-DP4TP4 (four GPUs) / NV-Kimi-K3-TP8DCP8EP8 (eight)
CUDA_VISIBLE_DEVICES=0,1,2,3 \
scripts/exec.sh env \
  MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
  ROUTE=ours \
  scripts/nv_glm53_dp4tp4/launch.sh

scripts/exec.sh env \
  MODEL_PATH=/path/to/Kimi-K3 \
  DRAFT_MODEL_PATH=/path/to/Kimi-K3-DSpark \
  ROUTE=ours \
  scripts/nv_kimik3_tp8dcp8ep8/launch.sh
```

## 5. Tests

Requires `pytest` in the SGLang environment (pre-installed in `docker/Dockerfile.sglang`).

```bash
# All three plugins' CPU tests (108 passed + 8 skipped without checkpoint paths)
scripts/exec.sh \
  python3 -m pytest tests/

# Include the 2 checkpoint HF-config checks (110 passed + 6 skipped)
GLM53_MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
K3_MODEL_PATH=/path/to/Kimi-K3 \
scripts/exec.sh \
  python3 -m pytest tests/
```

`tests/README.md` lists every test file.

## 6. Measure the numbers again

`scripts/bench/` holds the drivers that produced every published number in each plugin's README. One command runs them
all, one stage after the other (about 14 hours; `STAGES="..."` picks a subset), and another collects the results next
to the published values:

```bash
# Every stage; queues for the host's GPUs itself
GLM53_MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
K3_MODEL_PATH=/path/to/Kimi-K3 \
K3_DRAFT_MODEL_PATH=/path/to/Kimi-K3-DSpark \
scripts/bench/chain.sh \
  out/bench-$(date +%Y%m%d)

# Print each number next to the published baseline
python3 scripts/bench/collect.py \
  out/bench-$(date +%Y%m%d)

# Just NV-GLM-5.3-TP8 single prompts, ours then stock
MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
scripts/nv_glm53_tp8/ab.sh \
  out/ab
```

`scripts/README.md` lists every driver and what it measures.
