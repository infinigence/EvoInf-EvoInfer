---
name: serving-plugin-testing
description: 开源通用的推理插件端到端测速与精度验收方法论 —— 真原生基线交错 ABBA 评测、纯 Decode 与分 Batch 指标、Verify/Draft 拆分，以及从离线算子到语义评测集的多级精度对齐阶梯。English copy: SKILL.md.
---

# 推理插件测试：端到端测速与精度验收

> 英文版：[SKILL.md](SKILL.md)  
> 关联指南：`serving-plugin-port`（启动与绑定）、`kernel-task-tuning`（离线任务与精度校准）。

## 适用场景

在基线性能剖析（`baseline`）、单轮集成校验（`round`）或最终端到端 A/B 性能与质量验收（`e2e`、`e2e_full`）时使用本指南。

### 占位符约定
- `<plugin>`：外部推理模型插件仓库。
- `<PREFIX>`：插件环境变量前缀。
- `<bench_client>`：压测客户端环境。
- `<eval_client>`：精度评测客户端环境。

---

## 1. 测量基本准则

1. **真原生基线与共用启动命令的双臂环境隔离**：独立测原生基线时，必须关闭全部插件 entry-point 并取消外部模型类覆盖（`ROUTE=stock`）。当自动化 A/B 工具使用**同一条 `start_argv`** 启动 Arm A（基线快照）与 Arm B（候选快照）时，既不能将总融合开关设为 `0`（会把 Arm B 的新算子一并静默关掉），也不能让旧预置优化角色留在 Arm A 中污染基线；正确做法是直接使用 `e2e_harness.accept` 内置的 `server.arm_args`（`{"A": [...], "B": [...]}` 并在 `start_argv` 中通过 `{arm_args}` 展开）为双臂分别注入干净参数，或在无法拆分命令时显式将所有旧角色开关置 `0`、仅开启 Arm B 新增识别的候选专属开关，并从双臂服务日志核实 Arm A 跑的是纯原生路径、Arm B 真实命中了目标新算子。
2. **同卡紧邻交错配对**：在相同启动参数、构建版本、随机种子与同一卡锁窗口内，按 `ABBA` 或 `BAAB` 顺序交错运行基线（`A`）与候选（`B`），同一组 GPU 一次只运行一个服务。
3. **溯源与硬件健康**：每次评测完整记录 `git HEAD`、工作区状态、环境变量、启动参数及各卡 SM 频率（降频会悄无声息地扭曲加速比）。启动前确认显存 < 1 GiB，结束前按端口彻底停服再释放锁。

---

## 2. 速度评测

### 2.1 压测矩阵设计
- **单请求冒烟与一致性**：使用 greedy（`temperature=0`）、固定 prompt 与短输出，核查 `accept/round`、`ms/round`、TPOT 与 TTFT。
- **多分布服务矩阵**：覆盖目标 batch 宽度与按 `max_context_length` 缩放的 **>= 5 种批内 KV 长度分布**（`uniform_short`、`uniform_mid_short`、`one_long_rest_short`、`two_long_rest_short`、`mixed_bimodal` / `uniform_long`）。每条请求必须使用**互不相同的 prompt**（重复单条 prompt 会制造虚假的 prefix-cache 命中），非专门测试缓存时关闭 radix/prefix cache。
- **持续稳态 / 真实 Trace 压测（`steady_pressure`）**：用于暴露 KV 缓存饱和、preemption 风暴、尾窗吞吐衰减及 prefix 复用表现（在 DP attention 下测多轮复用时，应将同会话固定到同一 DP rank）。
- **预热波次**：正式计时波次前先发送预热请求，摊掉首次 JIT 编译开销。

### 2.2 核心指标口径
- **纯 Decode 吞吐**（算子优化首选）：仅统计命中目标 CUDA Graph 宽度区间的稳态 decode 步：
  `tok/s = mean_running_bs * accept_len / mean_step_gpu_ms * 1000`。
- **拆分 Verify 与 Draft 耗时**：按 batch 宽度分别报告 `verify_ms`、`draft_ms`、`accept_ms`、`state_commit_ms` 与 `round_ms`；算子收益以**相同接受长度下的 `ms/round` 或 `ms/step`** 为准（低精度或 MoE 模型的接受长度本身存在自然波动）。
- **跨 Batch 公平对比**：当两次运行的 batch 构成存在差异时，采用同 bs 配对或分 bs 桶等权平均，避免直接比较混合均值。
- **解码交互性**：`1000 / TPOT_p90_ms`（其中 `TPOT = (latency - TTFT) / (output_tokens - 1)`）。合理性自检：客户端 `TPOT_p50` 应保持在服务端 `step_ms / accept_len` 的 ~1.5× 以内；若远高于此，通常说明被 prefill 抢占主导而非 decode 内核瓶颈。
- **常见陷阱**：禁止用复制单条 prompt 评价算子速度；确认容量上限不会静默回退至 eager；仅测 greedy 无法暴露采样路径独有的 bug。

---

## 3. 多级精度对齐阶梯

按从局部到端到端的顺序逐级验证：

1. **离线算子 / 块 / 整层校验**：使用真实 checkpoint 权重对照引擎量化参考路径，覆盖全部 graph 宽度、padding 与边界用例，所有标定阈值通过且 100% 注入负对照失败。
2. **引擎录制回放准入（原生回放 vs 引擎实录）**：
   - 任何情况下调用后的 cache 必须**逐字节一致**。
   - **规则 A**（确定性区间，如短上下文）：selection 精确一致且输出逐 bit 一致。
   - **规则 B**（仅当引擎 top-k 算子存在跨次非确定性顺序）：top-k 输入逐 bit 一致、selection 集合一致且结构合法（数量、唯一性、因果性、请求归属），且喂入**录制顺序**二次回放时输出与 cache 逐 bit 一致；将自由顺序差值记为原生噪声下界。
   - **绝不豁免**：越界写非目标行/槽位、篡改只读输入、破坏真实请求。
   - **确定性准入失败排查**：保留录制并停止盲目重试；① 先核对多步状态链是否断链；② 按 rank/page/row 定位差异，区分 padding 语义、rank 归属、页表尾与真实数值问题；③ 用原生回放对照原生回放，先区分引擎自身非确定性与回放实现 bug。
3. **Eager 路由检查**：开启 `<PREFIX>_ROUTE_CHECK=1` 并关闭 graph 运行，确认每个目标层和模式均命中且 slot/页表断言通过。
4. **Draft `lm_head` Top-1 一致率**（投机/draft 算子）：比较引擎、基线与候选 hidden 经 draft `lm_head` 后的 top-1 预测（方差远低于端到端 accept length A/B）。
5. **引擎输出一致性与流畅度**：
   - 原版前向移植（无融合算子）：并发 1 greedy 输出必须与原生**逐字一致**。
   - 低精度量化算子：几十个 token 后允许合法浮点漂移，重点检查流畅度（无复读死循环、无乱码替换符）并转交语义与评测集把关。
6. **端到端语义盲评与权威评测集**：
   - 运行独立盲评语义探针（`datasets/semantic-v1` + `e2e_harness.accept`）对照 A/A 噪声基线，以及完整推理/问答评测集（注意为思考模型留足 `max_tokens`，避免截断拉低得分）。
   - 若指标掉出噪声带：先双臂重复复测，再逐个算子二分定位，切忌凭猜测归因。
