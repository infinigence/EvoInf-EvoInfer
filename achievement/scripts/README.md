# scripts

English | [中文](README.zh-CN.md)

Launchers, container wrappers, clients and the benchmark drivers. How they fit together: [docs/RUNNING.md](../docs/RUNNING.md).
Every script's header gives its usage.

## Launchers, one folder per plugin

Each launcher starts one SGLang server with the plugin's pinned flags. `ROUTE=ours` (default) loads the plugin,
`ROUTE=stock` launches stock SGLang with the same flags, so one script gives the A/B.

| file | what |
|---|---|
| `nv_glm53_tp8/launch.sh` | NV-GLM-5.3-TP8 on SGLang 0.5.23 (`K`, `PREFIX_CACHE`, `MML`, `PORT`, `OVERLAP_ARG`) |
| `nv_glm53_tp8/ab.sh` | NV-GLM-5.3-TP8 ours then stock on the same single prompts (probe, 1k twice, 10k), output ids compared |
| `nv_glm53_dp4tp4/launch.sh` | NV-GLM-5.3-DP4TP4 on SGLang 0.5.23 (`MAX_BS` per DP rank, `GRAMMAR_ARG`, PD flags appended) |
| `nv_glm53_dp4tp4/check.sh` | one NV-GLM-5.3-DP4TP4 server and its route checks: greedy 16 questions (texts compared across servers with `compare.py`) and GPQA |
| `nv_kimik3_tp8dcp8ep8/launch.sh` | NV-Kimi-K3-TP8DCP8EP8 on SGLang 0.5.23 (`MAX_BS`, `GRAMMAR_ARG`, PD flags appended) |

## Containers and wrappers (the NVIDIA host)

Each `exec*.sh` runs a command in its container with `achievement/` as the working directory and `models/sglang` + `achievement/` on PYTHONPATH.

| file | what |
|---|---|
| `exec.sh` | SGLang 0.5.23 container (`CONTAINER`, default `evoinf-evoinfer-sglang`; all three plugins) |
| `exec_pd.sh` | the 0.5.23 container with RDMA devices (`CONTAINER`, default `evoinf-evoinfer-sglang-pd`), mooncake on PYTHONPATH: real PD |
| `exec_client.sh` | a benchmark client (aiperf, `bench_serving`, `gpqa.py`) in the same 0.5.23 container (`CLIENT_HOME` overrides `HOME`) |
| `exec_client_k3.sh` | the same with Kimi-K3's dataset cache (`CLIENT_HOME_K3` overrides `HOME`) |
| `container.sh` | (re)creates the 0.5.23 container (`IMAGE`, optional `VENV` / `CONTAINER_HOME` / `DOCKER_MOUNTS`; omit `VENV` for self-contained images) |
| `container_pd.sh` | creates the RDMA sibling container (`/dev/infiniband`, memlock) |
| `pd_pypath/mooncake` | a symlink to the image's mooncake package: `exec_pd.sh` puts only this on PYTHONPATH (the whole image site-packages would shadow the 0.5.23 venv) |

## Shared tools

| file | what |
|---|---|
| `lock_run.sh`, `lock4_run.sh`, `lock1_run.sh` | run a command holding the host's GPU locks (8 GPUs, 4 GPUs, 1 GPU; `LOCKDIR`, default `/tmp/gpu-locks`); the bench drivers use them |
| `gen.py` | one greedy request to a running server, output ids and timings to JSON; `--compare` two such files |
| `gpqa.py` | GPQA-Diamond client (`--model`, `--concurrency`, `--effort`, `--rounds`, ...), one JSON line per answer |
| `compare.py` | compares `gpqa.py` result files question by question (greedy texts identical or not) |
| `decode_only.py` | decode speed from a server log: the pure-decode intervals, per running-batch bucket |

## bench/: the drivers behind every published number

`chain.sh <out dir>` runs every stage one after the other; `collect.py <out dir>` prints each result next to the
published baseline values.

| file | measures |
|---|---|
| `chain.sh` | all stages below, in order (about 14 hours; `STAGES=...` picks a subset; pass `GLM53_MODEL_PATH`, `K3_MODEL_PATH`, `K3_DRAFT_MODEL_PATH`) |
| `howto.sh` | the README's "how to run" as written: launch, the curl, stop by port |
| `glm53_tp8_agentx.sh` | NV-GLM-5.3-TP8, InferenceX AgentX at concurrency 1, mixed node, simulated accept 2.99 |
| `glm53_tp8_long.sh` | NV-GLM-5.3-TP8 single prompts at 1k / 100k (128k server) and 1M (1M server), ours and stock |
| `fakepd_glm53_dp4tp4.sh` | NV-GLM-5.3-DP4TP4 as a fake-KV PD decode node under AgentX (`VER=0523p` ours, `0523` stock) |
| `fakepd_kimik3.sh` | NV-Kimi-K3-TP8DCP8EP8 as a fake-KV PD decode node under AgentX |
| `kimik3_mixed.sh` | NV-Kimi-K3-TP8DCP8EP8 on a mixed node: greedy 16 questions, a bs 40 decode bench |
| `pd1p1d_glm53_dp4tp4.sh` | NV-GLM-5.3-DP4TP4 as a real 1-prefill-1-decode pair over RDMA: GPQA and AgentX |
| `gpqa.sh` | GPQA-Diamond for one plugin (`MODEL=bs1|dp4|k3`, `ROUTE=ours|stock`) |
| `stickyproxy.py` | session-sticky DP proxy in front of the fake-PD NV-GLM-5.3-DP4TP4 node (keeps the fake bootstrap host) |
| `fakepd_report.py` | per-bucket step time of the fake-PD runs (GLM: server-log decode lines; Kimi-K3: DSPARK's CUDA events) |
| `kimik3_steps.py` | Kimi-K3 verify / draft / step times per running batch from a mixed-node run |
| `collect.py` | every number of a `chain.sh` run next to the published one |

The AgentX client (`aiperf`) path is host-specific: set `AIPERF=` to override it. The AgentX drivers run 1200 s by
default; `DURATION` can go down to 900 s, not lower (aiperf's `agentx` scenario refuses a shorter run).
