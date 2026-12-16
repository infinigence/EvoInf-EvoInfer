# 运行插件

[English](RUNNING.md) | 中文

本文介绍如何安装和启动 **Achievement** 插件、发送请求、运行测试和复现基准测试。各插件的具体启动命令、固定参数、开关与性能数据
见 `models/sglang/` 下各自的 README；通用插件模式见[架构](ARCHITECTURE.zh-CN.md)。

## 环境要求

- 一台 8 × NVIDIA SM103 节点（NV-GLM-5.3-DP4TP4 只用其中 4 张卡），CUDA，Python 3.12。
- 一个 SGLang 0.5.23 环境（唯一受支持的版本，三个插件都支持）。插件本身除 SGLang 依赖外不需要额外包；
  Kimi-K3 启动脚本默认使用 `--load-format fastsafetensors`（需安装 `fastsafetensors`，`docker/Dockerfile.sglang` 已预装），运行 CPU 单元测试需安装 `pytest`。
- 模型权重：`GLM-5.3-NVFP4`（ModelOpt 混合 NVFP4）、`Kimi-K3` 及其 DSPARK draft `Kimi-K3-DSpark`。启动时通过
  `MODEL_PATH`（Kimi-K3 还需 `DRAFT_MODEL_PATH`）传入本地路径。

## 1. 安装插件

将 `achievement/` 插件包安装进 SGLang 环境（在 `achievement/` 目录下执行，或在仓库根目录改为 `-e ./achievement`），使 `models/sglang/*` 可被导入，并注册 `pyproject.toml` 中的三个 `sglang.srt.plugins` entry
point：

```bash
# python3 = SGLang 环境里的解释器
python3 -m pip install --no-deps --no-build-isolation -e .

# 如果 SGLang 的 venv 由 uv 创建且未安装 pip，改用：
uv pip install --python "$(which python3)" --no-deps --no-build-isolation -e .
```

要用这个环境自己的 `python3 -m pip`，不要直接用 `pip`：PATH 上的 `pip` 可能属于另一个解释器，那样插件会装到 SGLang 看不到
的地方。

一个服务进程只加载一个插件，由两个环境变量决定（启动脚本会同时设置）：

| 插件 | `SGLANG_EXTERNAL_MODEL_PACKAGE` | `SGLANG_PLUGINS` |
|---|---|---|
| NV-GLM-5.3-TP8 | `nv_glm53_tp8.model` | `nv_glm53_tp8` |
| NV-GLM-5.3-DP4TP4 | `nv_glm53_dp4tp4.model` | `none` |
| NV-Kimi-K3-TP8DCP8EP8 | `nv_kimik3_tp8dcp8ep8.model` | `nv_kimik3_tp8dcp8ep8` |
| 原生 SGLang | 不设置 | `none` |

`SGLANG_PLUGINS` 是白名单。真正的原生服务需要 `SGLANG_PLUGINS=none`，**并且**不能设置 `SGLANG_EXTERNAL_MODEL_PACKAGE`；
启动脚本的 `ROUTE=stock` 会同时做到这两点。

## 2. 启动服务（SGLang 0.5.23）

所有启动脚本都接受 `ROUTE=ours|stock`，同一个脚本就能用完全相同的参数做 A/B 对比。其他通用变量：`PORT`（默认 30000）、
`MML`（上下文长度，默认 131072）、`OVERLAP_ARG` 和 `GRAMMAR_ARG`。

各插件的具体启动命令、固定 SGLang 参数、开关与诊断工具见对应插件 README：

| 插件 | 启动脚本 | 插件 README |
|---|---|---|
| NV-GLM-5.3-TP8 | `scripts/nv_glm53_tp8/launch.sh` | [models/sglang/nv_glm53_tp8/README.zh-CN.md](../models/sglang/nv_glm53_tp8/README.zh-CN.md) |
| NV-GLM-5.3-DP4TP4 | `scripts/nv_glm53_dp4tp4/launch.sh` | [models/sglang/nv_glm53_dp4tp4/README.zh-CN.md](../models/sglang/nv_glm53_dp4tp4/README.zh-CN.md) |
| NV-Kimi-K3-TP8DCP8EP8 | `scripts/nv_kimik3_tp8dcp8ep8/launch.sh` | [models/sglang/nv_kimik3_tp8dcp8ep8/README.zh-CN.md](../models/sglang/nv_kimik3_tp8dcp8ep8/README.zh-CN.md) |

**PD decode 节点。** 在 NV-GLM-5.3-DP4TP4 或 NV-Kimi-K3-TP8DCP8EP8 的启动脚本后追加 `--disaggregation-mode decode` 和一个传输
后端，并用 `GRAMMAR_ARG=` 启动（开着 grammar backend 时 0.5.23 会在那里死锁，原生同样如此）。
`--disaggregation-transfer-backend fake` 可以单独测试 decode 节点；NV-GLM-5.3-DP4TP4 还要设置 `GLM53_FAKEPD_FILL_INDEX=1`。
在 decode 节点上，仅用于 decode 的权重布局会自动开启。单机真实 1 prefill + 1 decode 的配置（mooncake 走 RDMA、固定 HCA、
前面接 SGLang 的 mini LB）由 `scripts/bench/pd1p1d_glm53_dp4tp4.sh` 驱动。

**通用开关。** `GLM53_FUSED=0` / `K3_FUSED=0` 保留插件的模型类，但所有地方都走 SGLang 的 forward；
`GLM53_ROUTE_CHECK=1` / `K3_ROUTE_CHECK=1` 会在每个算子第一次被调用时打日志。

## 3. 发送请求

服务本身就是 SGLang，接口是 SGLang 的 OpenAI 兼容 API：

```bash
curl -s http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glm-5.3-nvfp4",
    "messages": [
      {
        "role": "user",
        "content": "用两句话解释投机解码。"
      }
    ],
    "max_tokens": 4096,
    "temperature": 1.0,
    "top_p": 0.95
  }'
```

`model` 填启动脚本设的名字（`glm-5.3-nvfp4`、`glm-5.3`、`kimi-k3`）。两个模型都会先思考：思考过程放在
`reasoning_content`，答案放在 `content`，所以 `max_tokens` 要给两者都留出余量——只给 512 的话会全部用在思考上，
`content` 是空的。

只按端口停止服务，不要用更宽泛的匹配模式：

```bash
pkill -u $(id -u) -f "[s]glang.launch_server.*--port 30000"

# 如果一分钟后端口仍被占用（服务可能卡在 SGLang 的 SIGTERM 收尾阶段），
# 强制结束：
pkill -9 -u $(id -u) -f "[s]glang.launch_server.*--port 30000"
pkill -9 -u $(id -u) -f "^sglang::"
```

第二个 `pkill -9` 会连同服务的 `sglang::` 工作进程一起结束；只在你没有其他 SGLang 服务在跑时使用。

## 4. 在 NVIDIA 主机上：容器和包装脚本

所有结果都在下面这些容器里跑出来。每个 `scripts/exec*.sh` 包装脚本都会在对应容器里运行命令，并以 `achievement/` 作为工作目录，将
`models/sglang` 与 `achievement/` 加入 PYTHONPATH。

| SGLang | 容器 | 包装脚本 | 启动脚本 |
|---|---|---|---|
| 0.5.23 | `evoinf-evoinfer-sglang`（由 `scripts/container.sh` 创建，可用 `CONTAINER` 覆盖） | `scripts/exec.sh` | `scripts/<插件>/launch.sh` |
| 0.5.23，真实 PD | `evoinf-evoinfer-sglang-pd`（`scripts/container_pd.sh`：同上，另映射了 RDMA 设备，可用 `CONTAINER` 覆盖） | `scripts/exec_pd.sh` | `scripts/nv_glm53_dp4tp4/launch.sh` |
| 0.5.23，压测客户端 | `evoinf-evoinfer-sglang`，可通过 `CLIENT_HOME` 指定 AgentX 数据集缓存目录 | `scripts/exec_client.sh`、`scripts/exec_client_k3.sh` | —— （只跑客户端） |

带 GPU 锁的驱动脚本（`scripts/lock*_run.sh`）默认使用 `LOCKDIR=/tmp/gpu-locks`；如果宿主机使用共享锁目录，可通过 `LOCKDIR` 覆盖。

```bash
# NV-GLM-5.3-TP8，本插件与原生使用完全相同的参数（SGLang 0.5.23）
scripts/exec.sh env \
  MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
  ROUTE=ours K=4 PORT=31100 \
  scripts/nv_glm53_tp8/launch.sh

scripts/exec.sh env \
  MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
  ROUTE=stock K=4 PORT=31100 \
  scripts/nv_glm53_tp8/launch.sh

# NV-GLM-5.3-DP4TP4（4 卡）/ NV-Kimi-K3-TP8DCP8EP8（8 卡）
CUDA_VISIBLE_DEVICES=0,1,2,3 \
scripts/exec.sh env \
  MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
  ROUTE=ours \
  scripts/nv_glm53_dp4tp4/launch.sh

scripts/exec.sh env \
  MODEL_PATH=/path/to/Kimi-K3 \
  DRAFT_MODEL_PATH=/path/to/Kimi-K3-DSpark \
  ROUTE=ours \
  scripts/nv_kimik3_tp8dcp8ep8/launch.sh
```

## 5. 测试

需要在 SGLang 环境中安装 `pytest`（`docker/Dockerfile.sglang` 已预装）。

```bash
# 三个插件的 CPU 测试（未设权重路径时 108 个通过 + 8 个跳过）
scripts/exec.sh \
  python3 -m pytest tests/

# 包含 2 个权重 HF config 校验（110 个通过 + 6 个跳过）
GLM53_MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
K3_MODEL_PATH=/path/to/Kimi-K3 \
scripts/exec.sh \
  python3 -m pytest tests/
```

`tests/README.zh-CN.md` 逐个列出了测试文件。

## 6. 重新测量

`scripts/bench/` 里是产出各插件 README 中公布数据的驱动脚本。一条命令按顺序跑完所有项（约 14 小时；`STAGES="..."`
可以只跑其中一部分），另一条命令把结果和公布的数字并排列出：

```bash
# 跑全部项；会自己排队等主机上的 GPU
GLM53_MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
K3_MODEL_PATH=/path/to/Kimi-K3 \
K3_DRAFT_MODEL_PATH=/path/to/Kimi-K3-DSpark \
scripts/bench/chain.sh \
  out/bench-$(date +%Y%m%d)

# 每个数字和公布的基线值并排输出
python3 scripts/bench/collect.py \
  out/bench-$(date +%Y%m%d)

# 只跑 NV-GLM-5.3-TP8 单条 prompt，先本插件后原生
MODEL_PATH=/path/to/GLM-5.3-NVFP4 \
scripts/nv_glm53_tp8/ab.sh \
  out/ab
```

`scripts/README.zh-CN.md` 逐个列出了驱动脚本及其测量内容。
