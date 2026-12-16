# Architecture

English | [中文](ARCHITECTURE.zh-CN.md)

This guide explains the shared pattern behind the **Achievement** plugins for SGLang: how they plug into the engine without
modifying its source code, how packages are structured, and how they preserve correctness and memory capacity. See
[running the plugins](RUNNING.md) for setup instructions and each plugin's `README.md` under `models/sglang/` for
plugin-specific details and SM103 performance results.

## The common pattern

Three packages under `models/sglang/`, one `pyproject.toml` with three entry points; nothing of SGLang's is
edited. A server loads exactly one plugin, chosen by `SGLANG_EXTERNAL_MODEL_PACKAGE` (the launch scripts set it).

| plugin | package | model classes replaced | parallel layout | spec decoding |
|---|---|---|---|---|
| NV-GLM-5.3-TP8 | `nv_glm53_tp8` | `GlmMoeDsaForCausalLM`, `GlmMoeDsaForCausalLMNextN` | TP8 | NextN (MTP) k = 3 / 4, topk 1 |
| NV-GLM-5.3-DP4TP4 | `nv_glm53_dp4tp4` | the same two | TP4 / DP4, DP attention | EAGLE (NextN) 5 / 1 / 6 |
| NV-Kimi-K3-TP8DCP8EP8 | `nv_kimik3_tp8dcp8ep8` | `KimiK3ForConditionalGeneration`, `DSparkDraftModel` | TP8 + DCP8 + EP8 | DSPARK block 7 |

**One layout, three packages.** Every package has the same shape:

| path | what |
|---|---|
| `plugin.py`, `config.py`, `compat.py` | the `sglang.srt.plugins` entry point; the checkpoint's shapes, asserted at load; the SGLang-version switches |
| `model/` | the model classes over SGLang's, by name (`SGLANG_EXTERNAL_MODEL_PACKAGE=<package>.model`). SGLang imports every module directly in this package at start-up, so only the model-class files live here |
| `model/forward/` | SGLang's forward written out as our layer loop (`TargetRoute`, `DraftRoute`), the route's predicate and its engine hooks |
| `ops/` | the operator adapters (one per operator family), `registry.py` (the operator table, the plans, the `*_FUSED*` switches) |
| `ops/fused/` | the vendored operator trees, byte for byte as the tuning task produced them |
| `ops/debug/` | diagnostics, all off by default (the plugin READMEs list them) |
| `mem/` | everything the plugin changes in SGLang's KV cache or memory: allocators, prefix caches, weight layouts re-laid in place, shared or released copies |

**Two hooks, no patch.**

1. `SGLANG_EXTERNAL_MODEL_PACKAGE=<package>.model`: SGLang registers our model classes over its own by architecture
   name. They subclass SGLang's, check the HF config against the package's `config.py` at load (one checkpoint, one
   layout, the shapes are constants), and build the *route* in `prepare_before_cuda_graph_capture` -- on every rank,
   in the same order, after the weights are processed and before any CUDA-graph capture, which is where every
   operator's collective `prepare` (symmetric memory over the TP group) runs.
2. `SGLANG_PLUGINS=<pkg>` + the `sglang.srt.plugins` entry point: engine hooks (`plugin.py`, SGLang's HookRegistry)
   where a route needs more than a model class -- the TP8 batch-1 route's allocator, prefix cache, graph gate and
   round graph. `SGLANG_PLUGINS` is a whitelist: **unset, SGLang loads every installed plugin**, so a truly stock
   server needs `SGLANG_PLUGINS=none` *and* no `SGLANG_EXTERNAL_MODEL_PACKAGE` (the external model package alone
   still turns the operators on).

**Route, registry, adapter, switches.** Each package has the same four parts:

- `model/forward/route.py` (`loop.py` on NV-GLM-5.3-TP8): SGLang's own forward for that model written out as our loop,
  so a layer can be served by a fused operator, a seam can be carried from one layer to the next, or a whole layer can
  be replaced. With no operator bound the route must stay SGLang's token for token (checked: greedy texts identical at
  concurrency 1 on all three).
- `ops/registry.py`: the registry (`name -> module, row counts served`) and the default operator per role; the
  `<PREFIX>_FUSED=0` master switch, `<PREFIX>_FUSED_<ROLE>=0` per role, `<PREFIX>_OP_<ROLE>=<name>` to pick another
  entry (`GLM53_` for both GLM packages, `K3_` for Kimi).
- `ops/`: the adapters -- SGLang's loaded module -> the operator's arguments, the operator's output -> what SGLang's
  module returns. An operator comes in as an instance-level `forward` on SGLang's module, armed only inside the
  route; `run` returns None to decline (prefill, a width it does not serve, a switch off) and the call falls
  through to `super().forward()`. Optional per-forward `prologue` for CUDA-graph re-arms.
- `ops/fused/<family>/<name>/`: the operator trees, **vendored verbatim** and read-only (a new version replaces the
  directory; import lines are the only edit allowed, `tools/relimport.py`).

**What the operators assume** (and the launchers pin): the checkpoint's shapes, the parallel layout, the KV layout
(fp8 KV, page 64), and that no other kernel runs concurrently on another stream -- persistent kernels, grid
barriers and peer spin waits. They serve the decode-side forwards inside CUDA graphs (target verify, draft); prefill
and extend are SGLang's everywhere.

**Memory discipline.** An operator usually wants its own weight layout. Each plugin avoids holding two copies:
NV-GLM-5.3-TP8 shares bit-identical copies and drops unread ones (`memfix`); DP4 releases SGLang's attention weights and
refills them for SGLang's rare own forwards (`fixmem`), or reads SGLang's in place (`native`); K3 re-lays the experts
inside SGLang's own storage on a decode node (`K3_WLAYOUT`). Which layout is used follows the node's role
(`server_args.disaggregation_mode`): on a PD decode node SGLang's own modules almost never run, so decode-only
layouts are free there.
