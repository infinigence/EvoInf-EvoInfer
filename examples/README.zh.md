# 示例与外部配置模板

> English version: [README.md](README.md)

切勿把私有路径、模型权重、凭据或运行数据直接放进本仓库。

## 1. 零 GPU 一键可运行示例（`quickstart-mock-hiker/`）

使用仓库自带的自包含 **Mock EvoKernel 优化器** 与 **Mock 推理插件**，在任意笔记本或纯 CPU 容器上约 5 秒跑完**真实控制器的完整流程**（`discover → baseline → capture → block.* → layer → integrate → round → e2e`）：

```bash
bash examples/quickstart-mock-hiker/run_example.sh
```

详见 [quickstart-mock-hiker/README.zh.md](quickstart-mock-hiker/README.zh.md)。

## 2. 生成真实外部配置工作区

针对真实 GPU 部署，使用脚手架在**本仓库之外**创建外部实验目录：

```bash
python3 harness/run.py scaffold ../my-experiment --workflow staged
# 或极简自主循环模式：
python3 harness/run.py scaffold ../my-experiment --workflow autonomous
```

## 3. 静态配置 Schema 参考

- `campaign.example.json`：完整 `staged` 流水线模板（`block.* → layer`、`serving_opt_enabled: false`、>= 5 种批内长度分布）。
- `campaign-autonomous.example.json`：极简 `autonomous` 循环模板（`baseline → optimize → e2e`）。
- `accept-site.example.json`：端到端交错 `ABBA` 性能与语义质量盲评站点配置模板（`python3 -m e2e_harness.accept`）。

完整说明见 [../HOW_TO_RUN.zh.md](../HOW_TO_RUN.zh.md) 与 [../docs/CONFIGURATION.zh.md](../docs/CONFIGURATION.zh.md)。
