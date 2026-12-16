# Methodology Skills

> 中文版：[README.zh.md](README.zh.md)

`EvoInfer` ships a set of **generic, site-agnostic methodology skills** that guide
stage agents and tuning cells across the optimization flow. Each skill is frozen by SHA-256
before a campaign starts and mounted read-only into the relevant stages.

## Skill Catalog

| Skill | Stages | Purpose | Languages |
|---|---|---|---|
| [kernel-task-tuning](kernel-task-tuning/SKILL.md) | `capture`, `block.*`, `layer` | Build engine-faithful operator and whole-layer tasks, design operator-aware workloads (>= 5 intra-batch length distributions), calibrate precision gates with negative controls, and enforce single-stream/GPU hygiene. | [EN](kernel-task-tuning/SKILL.md) · [中文](kernel-task-tuning/SKILL.zh.md) |
| [serving-plugin-port](serving-plugin-port/SKILL.md) | `discover`, `capture`, `integrate` | Build an out-of-tree serving plugin without modifying upstream engine code (see [Achievement](../achievement/README.md) as a reference), verify stock-forward token parity, and integrate tuned kernels behind switchable fallbacks. | [EN](serving-plugin-port/SKILL.md) · [中文](serving-plugin-port/SKILL.zh.md) |
| [serving-plugin-testing](serving-plugin-testing/SKILL.md) | `baseline`, `round`, `e2e` | Run paired ABBA performance evaluations against a true native baseline, isolate decode/verify/draft metrics, and walk the multi-tier accuracy alignment ladder. | [EN](serving-plugin-testing/SKILL.md) · [中文](serving-plugin-testing/SKILL.zh.md) |
| [hiker-e2e](hiker-e2e/SKILL.md) | Optimizer adapter (default) | Integrate [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel) into `EvoInfer` (`capture`, multi-GPU evaluation, `integrate`, and E2E acceptance). | [EN](hiker-e2e/SKILL.md) · [中文](hiker-e2e/SKILL.zh.md) |

## Using Skills in Your External `campaign.json`

`run.py scaffold` wires the core generic skills automatically. You can also select specific
entrypoints (e.g. `SKILL.zh.md`) or add your own external site/platform skills:

```json
{
  "skills": {
    "cell": [
      {"id": "kernel-task-tuning", "path": "/path/to/EvoInfer/skills/kernel-task-tuning"},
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

> **Open-source rule:** Skills inside this repository must stay free of hardcoded model names,
> accelerator SKUs, serving framework names, kernel DSLs, or private host paths. Put
> site-specific knowledge in external skill directories outside this repository.
