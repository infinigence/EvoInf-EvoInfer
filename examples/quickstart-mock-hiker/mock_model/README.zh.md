# Mock 推理模型插件（`mock_model/`）

> English version: [README.md](README.md)

供 `examples/quickstart-mock-hiker/` 使用的极简外部推理模型插件仓库（真实生产环境的外部推理框架插件可参考 [Achievement](../../../achievement/README.zh-CN.md)）。

```text
mock_model/
├── model_plugin.py    # 示例 Attention、MoE、DenseFFN 与 DecoderLayer 模块
├── fused/
│   └── __init__.py    # 默认关闭的逐算子环境变量开关与回退注册表
└── README.md / .zh.md
```

在 `integrate` 阶段，经 `mock_hiker` 权威评测胜出的算子会被原样引入 `fused/hiker/<task>/`，附带 `VENDORED_FROM.txt` 溯源记录，并挂在默认关闭的环境变量开关（`MOCK_FUSED_ATTN`、`MOCK_FUSED_MOE`、`MOCK_FUSED_LAYER`）之后。
