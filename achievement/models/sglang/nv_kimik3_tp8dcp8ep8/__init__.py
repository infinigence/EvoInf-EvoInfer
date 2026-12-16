"""nv-Kimi-K3-TP8DCP8EP8: Kimi-K3 at TP8 + DCP8 + EP8, 20-40 requests, DSPARK (block 7), with whole-layer and role
operators in front of SGLang's own modules and a fused DSPARK draft round.

  plugin.py    the sglang.srt.plugins entry point
  config.py    the checkpoint's shapes and layer roles, asserted against the HF config at load
  compat.py    the SGLang-version contracts (0.5.19 / 0.5.23)
  model/       the model classes over SGLang's, by name (SGLANG_EXTERNAL_MODEL_PACKAGE=nv_kimik3_tp8dcp8ep8.model);
               model/forward/route.py the layer loop
  ops/         the operator adapters, the DSPARK round, the registry and switches (registry.py), the vendored
               trees (fused/), the diagnostics (debug/)
  mem/         the memory changes: the experts and the KDA front rows re-laid in SGLang's own storage
"""
