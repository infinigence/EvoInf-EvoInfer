# 通用方法 Skill 目录

> English version: [README.md](README.md)

`EvoInfer` 内置了一组**通用、站点无关的方法论 Skill**，用于在整个优化流水线中指导各阶段 Agent 与调优 Cell。所有 Skill 均在 Campaign 启动前按 SHA-256 冻结，并以只读方式挂载到对应阶段。

## Skill 清单

| Skill | 适用阶段 | 核心作用 | 语言 |
|---|---|---|---|
| [kernel-task-tuning](kernel-task-tuning/SKILL.zh.md) | `capture`、`block.*`、`layer` | 构建忠实于引擎的算子与整层任务、设计按算子区分的 Workload（>= 5 种批内长度分布）、带负对照校准精度门控，以及单流防作弊与 GPU 卫生规范。 | [中文](kernel-task-tuning/SKILL.zh.md) · [EN](kernel-task-tuning/SKILL.md) |
| [serving-plugin-port](serving-plugin-port/SKILL.zh.md) | `discover`、`capture`、`integrate` | 零修改上游引擎开发外部推理模型插件（可参考 [Achievement](../achievement/README.zh-CN.md)）、验证原版前向逐 token 一致性，以及将调优内核安全接入可开关的回退架构。 | [中文](serving-plugin-port/SKILL.zh.md) · [EN](serving-plugin-port/SKILL.md) |
| [serving-plugin-testing](serving-plugin-testing/SKILL.zh.md) | `baseline`、`round`、`e2e` | 对照真原生基线执行交错 ABBA 测速、拆分纯 Decode/Verify/Draft 指标，并按多级精度对齐阶梯验收。 | [中文](serving-plugin-testing/SKILL.zh.md) · [EN](serving-plugin-testing/SKILL.md) |
| [hiker-e2e](hiker-e2e/SKILL.zh.md) | 优化器适配器（默认） | 将 [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) 接入 `EvoInfer`（`capture`、多卡评测、`integrate` 与端到端验收）。 | [中文](hiker-e2e/SKILL.zh.md) · [EN](hiker-e2e/SKILL.md) |

## 在外部 `campaign.json` 中加载 Skill

`run.py scaffold` 会自动接好核心通用 Skill。你也可以在配置里指定入口文件（如 `SKILL.zh.md`）或挂载自己外部的站点/平台知识库 Skill：

```json
{
  "skills": {
    "cell": [
      {"id": "kernel-task-tuning", "path": "/path/to/EvoInfer/skills/kernel-task-tuning", "entrypoint": "SKILL.zh.md"},
      {"id": "my-platform-guide", "path": "/path/to/external-skills/platform-guide"}
    ],
    "task_build": {
      "task": [{"id": "task-guide", "path": "/path/to/EvoInfer/skills/kernel-task-tuning"}],
      "precision": [{"id": "precision-guide", "path": "/path/to/EvoInfer/skills/serving-plugin-testing"}],
      "workload": [{"id": "workload-guide", "path": "/path/to/EvoInfer/skills/kernel-task-tuning"}],
      "dump": [{"id": "capture-guide", "path": "/path/to/EvoInfer/skills/serving-plugin-port"}]
    }
  }
}
```

> **开源边界原则：** 本仓库内的 Skill 严禁出现具体模型名、加速卡型号、推理框架名、Kernel DSL 名或私有主机路径。站点专属知识请存放在本仓库之外的外部 Skill 目录中。
