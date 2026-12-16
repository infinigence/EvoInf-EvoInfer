"""nv-GLM-5.3-DP4TP4: GLM-5.3-NVFP4 at DP4 TP4 with DP attention, 1-32 requests per DP rank, EAGLE (NextN) 5 / 1 / 6,
with whole-layer operators in front of SGLang's own modules.

  plugin.py    the sglang.srt.plugins entry point (the launchers run without it: SGLANG_PLUGINS=none)
  config.py    the checkpoint's shapes, layer roles and the DP4 TP4 layout, asserted at load
  model/       the model classes over SGLang's, by name (SGLANG_EXTERNAL_MODEL_PACKAGE=nv_glm53_dp4tp4.model);
               model/forward/route.py the layer loop
  ops/         the operator adapters, the draft operators, the registry and switches (registry.py), the vendored
               trees (fused/), the diagnostics (debug/)
  mem/         the memory changes: fixmem, the weight layouts, blocked W13, the draft's shared copies
"""
