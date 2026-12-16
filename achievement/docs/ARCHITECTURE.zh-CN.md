# 架构

[English](ARCHITECTURE.md) | 中文

本文介绍 **Achievement** 插件接入 SGLang 的通用模式：如何在不修改引擎源码的前提下挂载模型类与融合算子、统一的包目录结构，以及如何保持结果正确性与显存容量。安装与启动见[运行插件](RUNNING.zh-CN.md)，各插件的详细算子、开关与 SM103 性能结果见 `models/sglang/` 下各自的 `README.zh-CN.md`。

## 通用模式

三个包位于 `models/sglang/` 下，共用一个 `pyproject.toml`（声明三个入口点），不修改 SGLang 的任何代码。一个服务进程只加载一个插件，由 `SGLANG_EXTERNAL_MODEL_PACKAGE` 选择（启动脚本会设置它）。

| 插件 | 包 | 替换的模型类 | 并行布局 | 投机解码 |
|---|---|---|---|---|
| NV-GLM-5.3-TP8 | `nv_glm53_tp8` | `GlmMoeDsaForCausalLM`、`GlmMoeDsaForCausalLMNextN` | TP8 | NextN (MTP) k = 3 / 4，topk 1 |
| NV-GLM-5.3-DP4TP4 | `nv_glm53_dp4tp4` | 同上两个 | TP4 / DP4，DP attention | EAGLE (NextN) 5 / 1 / 6 |
| NV-Kimi-K3-TP8DCP8EP8 | `nv_kimik3_tp8dcp8ep8` | `KimiK3ForConditionalGeneration`、`DSparkDraftModel` | TP8 + DCP8 + EP8 | DSPARK block 7 |

**一种布局，三个包。** 每个包的结构相同：

| 路径 | 内容 |
|---|---|
| `plugin.py`、`config.py`、`compat.py` | `sglang.srt.plugins` 入口点；checkpoint 的形状，加载时断言；SGLang 版本开关 |
| `model/` | 按名字覆盖 SGLang 的模型类（`SGLANG_EXTERNAL_MODEL_PACKAGE=<package>.model`）。SGLang 启动时会直接 import 这个包下的每个模块，所以这里只放模型类文件 |
| `model/forward/` | 把 SGLang 的 forward 展开写成本插件的逐层循环（`TargetRoute`、`DraftRoute`），以及路线的判定条件和它的引擎钩子 |
| `ops/` | 算子适配器（每个算子族一个），`registry.py`（算子表、plan、`*_FUSED*` 开关） |
| `ops/fused/` | vendor 进来的算子目录，与调优任务产出的逐字节一致 |
| `ops/debug/` | 诊断工具，默认全部关闭（各插件的 README 中有列表） |
| `mem/` | 插件对 SGLang 的 KV cache 或显存所做的所有改动：分配器、前缀缓存、原地重排的权重布局、共享或释放的副本 |

**两个钩子，不打补丁。**

1. `SGLANG_EXTERNAL_MODEL_PACKAGE=<package>.model`：SGLang 按架构名把本插件的模型类注册在它自己的模型类之上。
   这些类继承 SGLang 的类，加载时用包内的 `config.py` 检查 HF config（一个 checkpoint，一种布局，形状都是常量），
   并在 `prepare_before_cuda_graph_capture` 中构建*路线*——在每个 rank 上、以相同顺序、在权重处理完之后且在任何
   CUDA graph 捕获之前，这也正是每个算子的集合通信 `prepare`（TP group 上的 symmetric memory）运行的位置。
2. `SGLANG_PLUGINS=<pkg>` + `sglang.srt.plugins` 入口点：引擎钩子（`plugin.py`，SGLang 的 HookRegistry），
   用于路线需要的不止一个模型类的场合——TP8 batch-1 路线的分配器、前缀缓存、graph gate 和轮 graph。
   `SGLANG_PLUGINS` 是白名单：**不设置时，SGLang 会加载所有已安装的插件**，所以真正的原生服务需要
   `SGLANG_PLUGINS=none`，*并且*不设置 `SGLANG_EXTERNAL_MODEL_PACKAGE`（单独设置 external model package
   仍会打开算子）。

**路线、注册表、适配器、开关。** 每个包都有相同的四部分：

- `model/forward/route.py`（NV-GLM-5.3-TP8 为 `loop.py`）：把该模型在 SGLang 中自己的 forward 展开写成本插件的循环，这样某一层可以由融合算子服务，接缝可以从一层带到下一层，或者整层可以被替换。在不绑定任何算子时，路线必须与 SGLang 逐 token 一致（已检查：三个插件在并发 1 下的 greedy 文本完全相同）。
- `ops/registry.py`：注册表（`name -> module, row counts served`）和每个角色的默认算子；`<PREFIX>_FUSED=0`
  总开关，`<PREFIX>_FUSED_<ROLE>=0` 按角色关闭，`<PREFIX>_OP_<ROLE>=<name>` 选择另一个条目（两个 GLM 包用
  `GLM53_`，Kimi 用 `K3_`）。
- `ops/`：适配器——把 SGLang 已加载的模块转成算子的参数，把算子的输出转成 SGLang 模块的返回值。算子以 SGLang 模块上
  实例级的 `forward` 接入，只在路线内部启用；`run` 返回 None 表示拒绝（prefill、不服务的宽度、开关关闭），此时调用
  回落到 `super().forward()`。可选的每次 forward 的 `prologue` 用于 CUDA graph 的 re-arm。
- `ops/fused/<family>/<name>/`：算子目录，**原样 vendor** 且只读（新版本替换整个目录；唯一允许的修改是 import 行，
  见 `tools/relimport.py`）。

**算子的前提假设**（启动脚本会固定这些条件）：checkpoint 的形状、并行布局、KV 布局（fp8 KV，page 64），以及
没有其他 kernel 在另一个 stream 上并发运行——因为有 persistent kernel、grid barrier 和 peer spin wait。它们服务
CUDA graph 内的 decode 侧 forward（target verify、draft）；prefill 和 extend 在所有地方都是 SGLang 的。

**显存纪律。** 算子通常需要自己的权重布局。每个插件都避免持有两份副本：NV-GLM-5.3-TP8 共享逐位相同的副本并丢弃
无人读取的副本（`memfix`）；DP4 释放 SGLang 的 attention 权重，并在 SGLang 少有的自身 forward 时重新填充
（`fixmem`），或者原地读取 SGLang 的权重（`native`）；K3 在 decode 节点上于 SGLang 自己的存储内重排 expert
（`K3_WLAYOUT`）。使用哪种布局取决于节点的角色（`server_args.disaggregation_mode`）：在 PD decode 节点上，SGLang
自己的模块几乎从不运行，所以只服务 decode 的布局在那里没有代价。
