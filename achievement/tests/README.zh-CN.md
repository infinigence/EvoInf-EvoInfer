# tests

[English](README.md) | 中文

CPU 测试，每个插件一个目录：不需要 GPU，也不起服务，但会 import SGLang 以使用它真实的类。要在 SGLang 环境里运行（不同目录下
有同名的测试模块，所以 `pyproject.toml` 里用了 pytest 的 importlib 模式）：

```bash
# 全部三个插件（未设权重路径时 108 个通过 + 8 个跳过）
scripts/exec.sh \
  python3 -m pytest tests/

# 包含 2 个权重 HF config 校验（110 个通过 + 6 个跳过）
GLM53_MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
K3_MODEL_PATH=/path/to/Kimi-K3 \
scripts/exec.sh \
  python3 -m pytest tests/

# 只跑一个插件的目录
scripts/exec.sh \
  python3 -m pytest tests/nv_kimik3_tp8dcp8ep8
```

## nv_glm53_tp8/（NV-GLM-5.3-TP8）

| 文件 | 个数 | 检查内容 |
|---|---:|---|
| `test_identity_allocator.py` | 6 | 单个请求时 slot = BASE + position，以及 SGLang 调用的 paged 接口 |
| `test_segment_cache.py` | 3 | 基于 SGLang 真实 radix cache 的 aa-segment 前缀缓存：请求结束后 KV 移到环里，命中时再搬回来 |
| `test_memfix.py` | 5 | memfix：chain / draft 的共享规则、RoPE 缓存、打包器的行前缀性质 |
| `test_kv_route.py` | 1 | `GLM53_KV_ROUTE`：identity 安装 batch-1 的钩子，paged 不安装 |
| `test_plugin_gate.py` | 2 | entry point 只在自己的模型包被选中时才安装钩子 |
| `test_policy.py` | 7 | `GLM53_FUSED*` 开关，以及每种层角色绑定哪个算子 |
| `test_route_limit.py` | 2 | 超过算子容量时，融合路线和 CUDA graph 都会被拒绝 |
| `test_route_modes.py` | 3 | `attn_full_1m` 的两种 indexer 方案：容量、一次 forward 走哪种模式、graph key |
| `test_idx_layer.py` | 5 | `ops/idx_layer.py` 构造的接口正是 vendor 进来的算子读取的那些 |
| `test_round_api.py` | 6 | 单 graph 投机轮读取的每个 SGLang 属性，在真实类上都存在 |
| `test_round_install.py` | 2 | 投机轮注册的每个钩子都指向真实的 SGLang 属性和已定义的函数 |
| `test_round_argmax.py` | 3 | 投机轮不取完整 logits 的 argmax 与拼起来的 logits 的 argmax 一致，包括并列的情况 |
| `test_round_keys.py` | 3 | 一个请求用哪个投机轮 graph，以及 SGLang 对模拟接受长度的抽样 |
| `test_round_relay.py` | 5 | 投机轮跳过 FutureMap：哪些被保留、从状态缓冲区取、何时刷新、顺序 |
| `test_paged_route.py` | 6 | paged 路线的绑定（代码保留，文档不涉及）：层角色、draft 方案、batch 参数 |
| `test_capture.py` | 1 | paged 路线的负载录制：触发条件、包装、一次 forward 写出的内容 |

## nv_glm53_dp4tp4/（NV-GLM-5.3-DP4TP4）

| 文件 | 个数 | 检查内容 |
|---|---:|---|
| `test_policy.py` | 6 | 开关、层角色和布局常量 |
| `test_layout_auto.py` | 2 | `GLM53_WEIGHT_LAYOUT=auto`：PD decode 节点上用 relayout，其他节点用 native |
| `test_fixmem_layout.py` | 3 | fixmem 布局在真实形状下的逆变换：算子的副本能逐比特还原出 SGLang 的张量 |
| `test_ks_2cta_switch.py` | 6 | K-split o_proj 的 2-CTA 开关（`GLM53_KS_2CTA`）确实传到了算子 |
| `test_layer_flags.py` | 4 | 整层算子跨 DP rank 的逐行到达标志协议的模型 |

## nv_kimik3_tp8dcp8ep8/（NV-Kimi-K3-TP8DCP8EP8）

| 文件 | 个数 | 检查内容 |
|---|---:|---|
| `test_config.py` | 3 | `config.py` 与权重自带的 HF config 一致 |
| `test_imports.py` | 3 | SGLang 侧的模块能在容器的 SGLang 上 import，并且用到的名字都存在 |
| `test_policy.py` | 5 | `FusedPolicy` 和注册表：开关、默认绑定的算子 |
| `test_wlayout.py` | 7 | 在 SGLang 存储里原地重排的专家布局和 front 行（`mem/inplace.py`）：何时开启，变换能否精确还原 |
