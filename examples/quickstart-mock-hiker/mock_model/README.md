# Mock Serving Plugin (`mock_model/`)

> 中文版：[README.zh.md](README.zh.md)

Minimal out-of-tree serving-plugin repository used by `examples/quickstart-mock-hiker/` (for a real production serving-plugin reference, see [Achievement](../../../achievement/README.md)).

```text
mock_model/
├── model_plugin.py    # Reference Attention, MoE, DenseFFN, and DecoderLayer modules
├── fused/
│   └── __init__.py    # Default-OFF per-operator environment switches & fallback registry
└── README.md
```

During the `integrate` stage, verified winning kernels exported by `mock_hiker` are vendored
under `fused/hiker/<task>/` with a `VENDORED_FROM.txt` provenance record and gated behind
default-OFF environment switches (`MOCK_FUSED_ATTN`, `MOCK_FUSED_MOE`, `MOCK_FUSED_LAYER`).
