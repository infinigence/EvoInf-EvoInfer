# scripts

[English](README.md) | 中文

启动脚本、容器包装脚本、客户端和基准驱动脚本。它们怎么配合使用，见 [docs/RUNNING.zh-CN.md](../docs/RUNNING.zh-CN.md)。
每个脚本的用法写在它的文件头注释里。

## 启动脚本：每个插件一个目录

每个启动脚本用插件固定的参数启动一个 SGLang 服务。`ROUTE=ours`（默认）加载插件，`ROUTE=stock` 用完全相同的参数启动原生
SGLang，所以同一个脚本就能做 A/B 对比。

| 文件 | 作用 |
|---|---|
| `nv_glm53_tp8/launch.sh` | NV-GLM-5.3-TP8，SGLang 0.5.23（`K`、`PREFIX_CACHE`、`MML`、`PORT`、`OVERLAP_ARG`） |
| `nv_glm53_tp8/ab.sh` | NV-GLM-5.3-TP8 先本插件后原生，跑同样的单条 prompt（probe、1k 两次、10k），对比输出 id |
| `nv_glm53_dp4tp4/launch.sh` | NV-GLM-5.3-DP4TP4，SGLang 0.5.23（每个 DP rank 的 `MAX_BS`、`GRAMMAR_ARG`，PD 参数追加在后面） |
| `nv_glm53_dp4tp4/check.sh` | 起一个 NV-GLM-5.3-DP4TP4 服务并做路线检查：greedy 16 道题（用 `compare.py` 跨服务对比文本）和 GPQA |
| `nv_kimik3_tp8dcp8ep8/launch.sh` | NV-Kimi-K3-TP8DCP8EP8，SGLang 0.5.23（`MAX_BS`、`GRAMMAR_ARG`，PD 参数追加在后面） |

## 容器和包装脚本（NVIDIA 主机）

每个 `exec*.sh` 都在对应容器里运行命令，并以 `achievement/` 作为工作目录，将 `models/sglang` 与 `achievement/` 加入 PYTHONPATH。

| 文件 | 作用 |
|---|---|
| `exec.sh` | SGLang 0.5.23 容器（`CONTAINER`，默认 `evoinf-evoinfer-sglang`，三个插件都用） |
| `exec_pd.sh` | 带 RDMA 设备的 0.5.23 容器（`CONTAINER`，默认 `evoinf-evoinfer-sglang-pd`），mooncake 加入 PYTHONPATH：真实 PD 用 |
| `exec_client.sh` | 在同一个 0.5.23 容器里跑压测客户端（aiperf、`bench_serving`、`gpqa.py`），可用 `CLIENT_HOME` 覆盖 `HOME` |
| `exec_client_k3.sh` | 同上，可用 `CLIENT_HOME_K3` 指定 Kimi-K3 的数据集缓存目录 |
| `container.sh` | （重新）创建 0.5.23 容器（需设 `IMAGE`，可选 `VENV` / `CONTAINER_HOME` / `DOCKER_MOUNTS`；自包含镜像可省略 `VENV`） |
| `container_pd.sh` | 创建带 RDMA 的兄弟容器（映射 `/dev/infiniband`，放开 memlock） |
| `pd_pypath/mooncake` | 指向镜像里 mooncake 包的符号链接：`exec_pd.sh` 只把它加入 PYTHONPATH（整个镜像 site-packages 会遮住 0.5.23 的 venv） |

## 公共工具

| 文件 | 作用 |
|---|---|
| `lock_run.sh`、`lock4_run.sh`、`lock1_run.sh` | 持有主机 GPU 锁（8 卡、4 卡、1 卡；`LOCKDIR`，默认 `/tmp/gpu-locks`）运行命令；基准驱动脚本会用到 |
| `gen.py` | 向运行中的服务发一个 greedy 请求，输出 id 和计时写成 JSON；`--compare` 对比两个这样的文件 |
| `gpqa.py` | GPQA-Diamond 客户端（`--model`、`--concurrency`、`--effort`、`--rounds` 等），每个回答写一行 JSON |
| `compare.py` | 逐题对比 `gpqa.py` 的结果文件（greedy 文本是否完全相同） |
| `decode_only.py` | 从服务日志算 decode 速度：只取纯 decode 的区间，按运行 batch 分组 |

## bench/：产出每一个公布数字的驱动脚本

`chain.sh <输出目录>` 按顺序跑所有项；`collect.py <输出目录>` 把每个结果和公布的基线值并排列出。

| 文件 | 测什么 |
|---|---|
| `chain.sh` | 下面所有项，按顺序（约 14 小时；`STAGES=...` 可以只跑一部分；需传入 `GLM53_MODEL_PATH`、`K3_MODEL_PATH`、`K3_DRAFT_MODEL_PATH`） |
| `howto.sh` | 原样执行 README 的"如何运行"：启动、curl 请求、按端口停止 |
| `glm53_tp8_agentx.sh` | NV-GLM-5.3-TP8，InferenceX AgentX 并发 1，混合节点，模拟接受长度 2.99 |
| `glm53_tp8_long.sh` | NV-GLM-5.3-TP8 单条 prompt：1k / 100k（128k 服务）和 1M（1M 服务），本插件和原生 |
| `fakepd_glm53_dp4tp4.sh` | NV-GLM-5.3-DP4TP4 作为 fake KV 的 PD decode 节点跑 AgentX（`VER=0523p` 本插件，`0523` 原生） |
| `fakepd_kimik3.sh` | NV-Kimi-K3-TP8DCP8EP8 作为 fake KV 的 PD decode 节点跑 AgentX |
| `kimik3_mixed.sh` | NV-Kimi-K3-TP8DCP8EP8 在混合节点上：greedy 16 道题、bs 40 的 decode 基准 |
| `pd1p1d_glm53_dp4tp4.sh` | NV-GLM-5.3-DP4TP4 走 RDMA 的真实 1 prefill + 1 decode：GPQA 和 AgentX |
| `gpqa.sh` | 一个插件的 GPQA-Diamond（`MODEL=bs1|dp4|k3`，`ROUTE=ours|stock`） |
| `stickyproxy.py` | fake-PD 的 NV-GLM-5.3-DP4TP4 节点前面的会话粘滞 DP 代理（保留假的 bootstrap host） |
| `fakepd_report.py` | fake-PD 测试按区间统计的每步耗时（GLM：服务日志的 decode 行；Kimi-K3：DSPARK 的 CUDA event） |
| `kimik3_steps.py` | 从混合节点的运行里按运行 batch 统计 Kimi-K3 的 verify / draft / step 耗时 |
| `collect.py` | 把一次 `chain.sh` 运行的每个数字和公布的值并排列出 |

AgentX 客户端（`aiperf`）的路径和主机有关：用 `AIPERF=` 覆盖。AgentX 驱动脚本默认跑 1200 秒；`DURATION` 最低可设到
900 秒，不能更低（aiperf 的 `agentx` 场景会拒绝更短的运行）。
