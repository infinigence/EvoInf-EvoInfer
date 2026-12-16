"""nv-GLM-5.3-TP8: GLM-5.3-NVFP4 at TP8, one request at a time (NextN / MTP k = 3 / 4, the whole decode round one CUDA
graph, up to a 1M context), with fused operators in front of SGLang's own modules.

  plugin.py    the sglang.srt.plugins entry point: profile marks, then model/forward/hooks.install
  config.py    the checkpoint's shapes at TP8, asserted against the HF config at load
  compat.py    the one SGLang-version switch (0.5.19 / 0.5.23 layer seams)
  model/       the model classes over SGLang's, by name (SGLANG_EXTERNAL_MODEL_PACKAGE=nv_glm53_tp8.model);
               model/forward/ the layer loop, the route, the one-graph round, the graph hooks
  ops/         the operator adapters, the registry and switches (registry.py), the vendored trees (fused/),
               the diagnostics (debug/)
  mem/         the KV and memory changes: the identity allocator, the aa-segment prefix cache, memfix
"""
