# tests

English | [中文](README.zh-CN.md)

CPU tests, one folder per plugin: no GPU and no server, SGLang imported for its real classes. Run them in an SGLang
environment (same-named test modules across folders, hence pytest's importlib mode in `pyproject.toml`):

```bash
# All three plugins (108 passed + 8 skipped without checkpoint paths)
scripts/exec.sh \
  python3 -m pytest tests/

# Include the 2 checkpoint HF-config checks (110 passed + 6 skipped)
GLM53_MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
K3_MODEL_PATH=/path/to/Kimi-K3 \
scripts/exec.sh \
  python3 -m pytest tests/

# One plugin's folder
scripts/exec.sh \
  python3 -m pytest tests/nv_kimik3_tp8dcp8ep8
```

## nv_glm53_tp8/ (NV-GLM-5.3-TP8)

| file | tests | checks |
|---|---:|---|
| `test_identity_allocator.py` | 6 | slot = BASE + position for one request, and the paged interface SGLang calls |
| `test_segment_cache.py` | 3 | the aa-segment prefix cache over SGLang's real radix cache: a finished request's KV moves to the ring and comes back on a hit |
| `test_memfix.py` | 5 | memfix: the chain / draft sharing rule, the RoPE cache, the packer's row-prefix property |
| `test_kv_route.py` | 1 | `GLM53_KV_ROUTE`: identity installs the batch-1 hooks, paged installs nothing |
| `test_plugin_gate.py` | 2 | the entry point installs its hooks only for its own model package |
| `test_policy.py` | 7 | the `GLM53_FUSED*` switches and which operator each layer role binds |
| `test_route_limit.py` | 2 | past the operators' capacity the fused route and the CUDA graphs are refused |
| `test_route_modes.py` | 3 | `attn_full_1m`'s two indexer plans: the capacities, the mode a forward takes, the graph keys |
| `test_idx_layer.py` | 5 | the surface `ops/idx_layer.py` builds is what the vendored operator reads |
| `test_round_api.py` | 6 | every SGLang attribute the one-graph round reads exists on the real classes |
| `test_round_install.py` | 2 | every hook the round registers names a real SGLang attribute and a defined function |
| `test_round_argmax.py` | 3 | the round's argmax without full logits equals the argmax over the gathered logits, ties included |
| `test_round_keys.py` | 3 | which round graph a request gets, and SGLang's draw of the simulated accept length |
| `test_round_relay.py` | 5 | the round's FutureMap skip: what is held, served from the state buffers, flushed, in order |
| `test_paged_route.py` | 6 | the paged route's binding (kept, not documented): layer roles, the draft plan, the batch arguments |
| `test_capture.py` | 1 | the paged route's workload recorder: the trigger, the wrappers, what one forward writes |

## nv_glm53_dp4tp4/ (NV-GLM-5.3-DP4TP4)

| file | tests | checks |
|---|---:|---|
| `test_policy.py` | 6 | the switches, the layer roles and the layout constants |
| `test_layout_auto.py` | 2 | `GLM53_WEIGHT_LAYOUT=auto`: relayout on a PD decode node, native elsewhere |
| `test_fixmem_layout.py` | 3 | fixmem's layout inverses at the real shapes: an operator's copy restores SGLang's tensors bit for bit |
| `test_ks_2cta_switch.py` | 6 | the K-split o_proj 2-CTA switch (`GLM53_KS_2CTA`) reaches the operator |
| `test_layer_flags.py` | 4 | a model of the layer operator's per-row arrival-flag protocol across DP ranks |

## nv_kimik3_tp8dcp8ep8/ (NV-Kimi-K3-TP8DCP8EP8)

| file | tests | checks |
|---|---:|---|
| `test_config.py` | 3 | `config.py` against the checkpoint's own HF config |
| `test_imports.py` | 3 | the SGLang-side modules import against the container's SGLang and see the names they use |
| `test_policy.py` | 5 | `FusedPolicy` and the registry: the switches, the operators bound by default |
| `test_wlayout.py` | 7 | the expert layouts and front rows re-laid in SGLang's storage (`mem/inplace.py`): when they are on, the transforms invert exactly |
