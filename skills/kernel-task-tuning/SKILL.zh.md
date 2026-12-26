---
name: kernel-task-tuning
description: 开源通用的算子与整层调优任务构建及运维指南 —— 稳态录制、按算子类型设计 Workload（MoE 关注 BS 与专家分布，Attention 区分是否依赖 seq_len 并覆盖 >= 5 种批内长度分布）、忠实于引擎的量化 Reference、带强制负对照的精度门控，以及单流防作弊与 GPU 锁规范。English copy: SKILL.md.
---

# 算子与整层调优任务：Workload 设计、精度门控与 Cell 运维

> 英文版：[SKILL.md](SKILL.md)  
> 关联指南：`serving-plugin-port`（录制与集成）、`serving-plugin-testing`（端到端测速与精度验证）。

## 适用场景

在构建冻结的算子/整层调优任务（`capture` 阶段）或运行隔离调优 Cell（`block.*`、`layer`、`route` 阶段）时使用本指南。

### 占位符约定
- `<optimizer>`：算子优化器仓库快照。
- `<experiment>`：外部实验配置目录（位于本仓库之外）。
- `<cell>`：当前隔离调优 Cell 目录。
- `<plugin>`：外部推理模型插件仓库。
- `<workloads>`：位于 `<optimizer>` 之外的只读录制数据目录。
- `<checkpoint>`：只读模型权重目录。
- `<lockdir>`：宿主机共享 GPU 锁目录。

---

## 1. 核心原则

1. **粗粒度功能块切分 → 异构整层流水线（精准挂载块级结果）**：按**通信边界**将模型切分为完整的单卡功能块（例如完整 MoE 块涵盖前投影 + 路由 + 量化 + 路由专家 + 共享专家 + 后投影；完整 Attention 块），而不是把子算子拆碎，以释放跨子算子融合上限。对于存在 >= 2 种不同 `(blocks, collectives)` 结构签名的异构模型（例如 `kda_moe` 与 `mla_moe`/`dsa_moe`，以及单层 Dense `kda_mlp`），在 `r0.discover` 输出 `layer_plan` 并在 `r0.baseline` 实测 `layer_variant_shares`：高占比变体自动拆成独立 `layer.<variant>` 任务（并按 `blocks` 精准只读挂载对应上游 `block.*` 优胜种子到 `e2etool-seeds/`），微小边缘层自动跳过，同构微差异（如周期性块写入）通过 `special_flags` 留在同一变体内（默认免填 `inherited_seeds.json`，`gates.require_layer_seed_inheritance=false`）。最后按需执行组合路线、回接框架与端到端 A/B 验收。框架/Host 层调优（`serving_opt`）默认关闭。
2. **仅限 `forward()` 计算范围（元数据不在调优范围内）**：算子与整层调优（`block.*`、`layer`、`route`）**仅针对 `forward()` 内部的计算内核与层内集合通信**（Attention、MoE/FFN、Norm、激活、量化、残差与 TP/EP/DP 通信）。推理框架的前向元数据准备、KV/页表规划与跨层 Host 记账**明确不在调优范围内**——只将框架预先准备好的元数据张量作为 `forward()` 只读输入使用。
3. **Reference 必须忠实于引擎真实计算与通信路径（严禁制造假加速与通信降级）**：每个任务的 `reference` 必须复现推理引擎实际的量化计算路径、权重布局、**多卡真实集合通信后端**与延迟量级。**严禁**把低精度权重反量化后写成慢速 Python 循环；在多卡 `layer`/`route` 任务中**严禁**用通用 `dist.all_reduce` / `dist.all_to_all_single`（NCCL `RING_LL`）替代线上真实使用的自定义/融合快通信（如 `k3_ar_fusion`、`all_reduce_low_sm`、`custom_all_reduce`、FlashInfer MNNVL `decode_cp_a2a`——否则离线基线虚高、调优刷通信虚分，且集成易把慢 NCCL 带上线）；也**严禁**在 `run()` 计时路径中引入原版引擎仅在初始化阶段执行一次的 `workspace.zero_()`、`.contiguous()` 或 `.clone()` 开销。冻结前运行 `eval.py --profile-smoke` 记录 `smoke.json` 中的 `top_kernels`（多卡任务强制非空，默认通过 `gates.require_collective_parity` 拦截静默回退内核与未对齐的 `ncclDevKernel_*` 通信降级），并在 `baseline_table.json` 记录 `serving_profile_ms` 以校验离线基线延迟与真实 `r0.baseline` 一致性（`gates.baseline_parity_bounds` 默认 `[0.5, 2.0]`）。
4. **权重只读按需读取，绝不拷贝**：直接从只读 `<checkpoint>` 挂载按需读取目标 >= 3 个层的权重分片（如通过 `safetensors.safe_open` 与权重索引，仅加载目标层 shard），在 `setup()` 中调用引擎自身后处理函数完成格式转换；严禁将权重拷贝进任务目录、Cell 目录或资产包。
5. **轻量规范任务资产包（`bench_assets/`）**：将轻量任务资产（`capture/` 稳态录制张量 + 含 sha256 的 `meta.json`、`baselines/` 只读引擎原版参考源码、可选 `references/` 历史最优种子、`docs/` 文档）统一存放于运行级 `request.bench_assets_dir`，并锁定 `benchmarks_sha` 与 `evaluator_sha256`。任何评测运行期间禁止修改共享评测脚本。

---

## 2. 分步构建调优任务

### 第 1 步：明确算子契约与极简 5 文件任务包
- 写清每个 rank 的数学定义（**精确算子语义公式**、累加精度、激活/Norm 规则）、输入输出张量的**精确 shape、dtype 与量化权重/scale 的 swizzle 布局**（避免 Agent 浪费整轮时间逆向 layout）、通信边界（单卡 block 不含集合通信，`layer` 负责整层通信）、只写输出缓冲预填 `NaN` 规则，以及起跑线模式。
- 面向 EvoKernel/Hiker 自定义算子时，按极简 5 文件注册任务目录（`definition.json`、`reference.py`、`workload.jsonl`、`timings.csv`、`eval.py`——写全 `timings.csv` 的 `workload,baseline_ms,sol_ms` 后无需 `baseline.py`），并配合轻量的 `request.bench_assets_dir`（`capture/`、`baselines/`、`references/`、`docs/`）。
- **`workload.jsonl` 前 4–6 行必须排成最具代表性的 `--quick` 开发子集**（覆盖最窄、中等、最宽、padding 及偏斜/长尾 case），因为 EvoKernel 的 `hiker selftest --quick` 与 `hiker submit` 预检固定截取 `workload.jsonl` 靠前的行。

### 第 2 步：少量稳态种子录制 + 离线真实张量排列组合（单次起服）
- **按当前推理引擎与版本核查并重写录制钩子（严禁盲目复用旧版脚本）**：`<plugin>` 中已有的录制钩子（capture hook）强依赖其编写时所对应的特定推理引擎及特定版本内部接口（模块 `forward()` 参数签名、Batch 元数据字段名、残差/层间 seam 载体结构、KV 池属性等）。在拉起种子采集服务前，必须先核查目标环境中**实际运行的推理引擎源码**；若切换了引擎版本或更换了推理框架导致参数/接口不一致，**必须由 capture agent 重新编写或适配录制钩子**（优先采用 `*args, **kwargs` 透传、`getattr` 字段回退，并在保存回调外加 `try/except` 隔离，确保录制异常不会打崩推理 worker）。凡是通过上下文变量跟踪当前层号（如 `cap.layer = layer_id`）的包装器，**必须**在 `try ... finally: cap.layer = -1` 中重置层号并在子模块钩子内校验 `layer.layer_id == cap.layer`，同时录制服务强制关闭 overlap schedule，防止未包装的相邻层覆写目标层的录制张量。
- 在未优化的原版推理路径下（所有实验融合开关置 OFF，保持 CUDA Graph 开启，仅将待录制模块切为 eager）**只起服 1 次**，录制 **2–3 组高覆盖的稳态种子批次**，**严禁**为每个矩阵 case 反复重启服务逐一实录：
  - **种子 A（长上下文稳态池）**：`bs = max_bs` 长上下文请求的稳态 `DECODE` / `TARGET_VERIFY` 全 rank 录制，产出真实长序列激活、长 KV 页、路由分布与多卡整层 seam。
  - **种子 B（短/中上下文稳态池）**：`bs = max_bs` 短/中上下文请求的稳态录制，覆盖低于及跨越稀疏 top-k 临界线的真实序列与 KV 页。
  - **可选种子 C（`bs=1` 校准锚点）**：1 轮 `bs=1` 稳态录制，用于单并发端到端对齐校准。
- **跳过预热步**：录制稳态 `DECODE` 与 `TARGET_VERIFY` 步（跳过 prefill 后初期迭代，避免共享前缀导致路由分布退化）。
- **严禁跨 Phase 冒充**：绝不能拿 `EXTEND` / prefill 激活切片冒充稳态 decode 或 target-verify workload。
- **多层覆盖**：至少录制 **>= 3 个不同层**（如前、中、后层），使回放链相邻调用轮换不同层的权重，避免权重常驻 L2 缓存导致计时失真。
- **离线真实张量排列组合**：先用这 2–3 组原始实录与引擎输出完成 `reference` 精确校准，再**离线对同 Phase 真实录制张量做切片、按页截断 KV、重排或拼接**，秒级生成全部矩阵 case（5 种批内分布、各 batch 宽度）与框架衍生 Padding 用例（全程零 `torch.randn`），由已校准的 `reference` 真实内核给出权威参考输出。
- 失败或废弃的录制应立即清理；严禁在录制进程运行期间修改正在执行的脚本。

### 第 3 步：按算子类型设计 Workload
控制每个任务在精炼且具代表性的规模内（通常 <= 60 条 workload，外加快速开发子集）：

- **MoE 块**：重点覆盖引擎实际捕获的 **Batch Size / 汇聚 token 宽度（`M`）** 与 **专家路由分布多样性**——包括均衡与偏斜路由、高负载与未激活专家、完全相同行、全零行以及 padding 宽度；KV 序列长度不是主要变量。
- **Attention 块（必须先分辨是否依赖 KV `seq_len`）**：
  - **依赖 `seq_len` 的变体**（全量/稠密 KV 注意力、KV indexer 打分、扫描全上下文的 paged attention）：按部署最长上下文（`max_context_length`）在 **batch 内构造至少 5 种不同长度分布**：
    1. `uniform_short`：全短请求（如 1k–2k tokens）；
    2. `uniform_mid_short`：平均中短（如 4k–16k 或最长上下文的 5%–15%）；
    3. `one_long_rest_short`：1 条超长（接近最长上下文）+ 其余全短；
    4. `two_long_rest_short`：2 条超长 + 其余全短；
    5. `mixed_bimodal` / `uniform_long`：长短混合双峰/阶梯分布或全长；
    并覆盖 DP/rank 负载不均衡（含空闲 rank）与 graph padding。
  - **不依赖 `seq_len` / 固定宽度的变体**（选完固定 top-k 后的稀疏注意力、固定滑窗或固定状态线性注意力）：重点覆盖 batch 宽度、有效/padding 行数及 top-k/状态占用，无需无意义地遍历原始 KV 长度。
- **整层（`layer`）任务**：综合覆盖上述所有维度——目标 graph batch 宽度、>= 5 种批内 KV 长度分布、专家路由多样性、多 rank 不均衡与完整集合通信。
- **从推理框架源码推导 Padding 规则（严禁凭猜测设粒度或填充值）**：由于录制在 eager 态进行，所有带 padding 的 workload 必须严格依据**当前推理框架的真实源码**（在 `discover`/`capture` 阶段提供 `file:symbol` 依据）来构造：
  1. **核查真实 CUDA Graph 捕获粒度（`capture_bs`）**：读取推理框架在当前启动参数（是否开启投机解码、DP/TP 对齐、`max_bs`、是否禁用 padding）下的真实捕获档位列表。**仅对真实存在向上取整的未捕获 batch 构造单卡图档位 padding** `(bs_real -> G_next)`（例如框架对 `1..max_bs` 逐个整数都捕获了图时，严禁凭空捏造 `1 -> 4` 的单卡图 padding 用例）。
  2. **区分单卡图档位 Padding 与跨卡 DP Padding（全 rank 必须统一补齐至 `bs_pad`，杜绝 NCCL 死锁）**：跨 rank DP padding（`bs_real -> max_r(bs_r)`，含 `bs_real = 0` 的 IDLE rank 以及 `len(slots) < bs_pad` 的 `pad-rank0` / `pad-skew`）仅在开启 DP attention / DP gather 且不同 rank 分配到不等请求数时才会发生。多卡集合通信任务中，每个 rank 的**全部张量**（激活、残差/层间 seam、`positions`、页表、稀疏 index 池及实录锚点输出）都必须按推理引擎真实的 **DP-padded 非零宽度（`bs_pad * rows_per_request` 行）** 补齐；IDLE rank 录制页表为空时，带索引层必须传带类型的空张量 `(0, ...)` 而非 `None`，且 `check()` 在校验完 shape 和有限性后安全跳过空的 `real_index`。否则单 rank 提前抛错会导致其余 rank 在集合通信里永久死锁。
  3. **分阶段逐张量核对框架真实的填充常量（区分 Warmup/Capture 与运行时 Replay Padding）**：同时检查框架的 **Warmup / dummy-run / 图捕获初始化代码** 与 **运行时 Replay 准备 / DP padding / Attention 后端元数据构造代码**，严禁混为一谈或凭猜测设值（例如同一字段在 warmup/捕获期可能初始化为 `0`，而在真实 replay padding 期却填充为 `-1` 或 `1`，pad 行可能残留陈旧有限激活、只写输出预填 NaN）。在 DP 补齐请求表缺失尾部行时，严格按框架核实后的运行时常量（如 `pad_seq_len` / 映射到零值 scratch page 的 `pad_token_loc`）补齐后再重建元数据；校验只统计真实有效行（`bs_real`），并断言 pad 区域与非目标槽位无任何越界写入。
- **强制 CUDA Graph 基线 + 元数据规划与页表压缩全量移出图外（Attention 与整层任务均强制执行）**：长上下文录制的物理 KV page ID 往往高度稀疏、跨度可达数百万。**严禁**直接按物理 ID 分配 `pages.max() + 1` 大小的 KV pool（单层组即可吃掉数十 GiB 显存并引发页表越界）。必须在 **单卡 Attention 块与多卡整层任务中一致地** 将所有被引用的物理 page ID 压缩重映射至稠密逻辑区间 `[0, N_used)`（外加 1 个零值 scratch page 给 padding 行），并同步重映射 `req_to_token` 与 `out_cache_loc`。**所有算子（`block.*`）与整层（`layer`）任务必须以 CUDA Graph 回放作为基线（严禁设置 `use_cuda_graph = False` 回退 eager 计时，`bench_core.py` 与 `task_contract.py` 会直接拦截）**：必须把**全部元数据规划**（`make_meta` / `refresh_meta` / paged-KV planner）、页表压缩（`build_dense_page_map`、`compact_kv_pool`、`clamp_dp_padded_requests`）、`torch.unique`、`.cpu()` 及临时缓冲分配**统统移到图外 `setup()` / `task.build()` 预计算完成**，仅将静态张量与预构建元数据传入 `run()`，确保 `run()` 内只包含纯 GPU 计算内核（及整层集合通信），绝不把主机准备开销计入基线。
- **多卡权重分片与融合投影切分对齐**：回放某条录制在 rank `r` 上的 workload 时，必须加载对应 rank `r` 的 TP/EP 权重分片（严禁对其他 rank 录制的样本硬加载 rank 0 权重），并按引擎真实的量化/权重加载映射核对融合投影分块顺序（如 `[gate, up]` 与 `[up, gate]`）。

### 第 4 步：计时与噪声标定
- 每次 CUDA Graph 回放串联 **>= 3 个不同层**（摊薄 launch 开销），与 `reference` 做交错 `AB/BA` 计时。多卡任务单次样本取最慢 rank，单条 workload 取所有配对的中位数。
- 至少运行 2 轮 `reference` 自测（baseline-as-candidate）以测量运行噪声，设定 `keep_threshold >= p90_noise`。
- **`reference.py` 必须支持双重加载（直接复制作为候选项冒烟）**：EvoKernel `prepare_baseline` 会把 `reference.py` 原样复制到 `submit/kernel.py` 并以不同模块名加载两次（`engine_reference` 与 `candidate_solution`）。严禁仅测 `identity.py` 包装层，也严禁让 `run()` 直接读取仅由 `task.build()` 绑定在 `engine_reference` 上的当前模块全局变量（否则第二份模块内全局变量为空，会在 `prepare_baseline` 报 `KeyError`/`NoneType`）；应把运行状态通过 `case.calls` 参数传入，或通过 `engine_reference` 注册的规范 `sys.modules` 别名读取，并在冒烟时直接拿 `reference.py` 原样副本做 `--solution` 验证。

### 第 5 步：生成三文档体系（`TASK.md`、`DEVICE.md`、`ADDITIONAL.md`）并强制跑 `run.py preflight`
- **`TASK.md`（冻结的算子/整层契约，硬件无关）**：写清精确函数签名、算子数学语义、张量与量化 scale 布局、显存与权重布局约束、单流/无状态规则、噪声下界、保留阈值、逐 workload 基线耗时（同步写入 `timings.csv`）及精度标定依据。必须使用真正的 Markdown 章节标题（`## <Section>`）覆盖 `cell.preflight.task_sections` 要求的**全部章节**（`## Objective`、`## Scoring`、`## Start`、`## Contract`、`## Rules`、`## Correctness`、`## Workloads`、`## Engine`——严禁用行内粗体 `**Start:**` 代替标题）。
- **`DEVICE.md`（静态站点硬件与 Profiling 手册）**：在 `campaign.json -> cell.device_doc` 统一配置（无需 `capture` 生成），包含 GPU 执行命令（`hiker gpu-run`）、退出码表以及 `ncu`/`run-iket`/`nsys` Profiling 实操规范。
- **`ADDITIONAL.md`（任务级与动态调优指导）**：通过 `python3 <harness>/run.py render-additional slots.json --out <task>/ADDITIONAL.md` 渲染本算子特有的 `profile_focus`、`attempt_topics`、`workload_provenance` 及实现模式（**渐进优化** vs **深度重写**——是否禁止直接调用原库 fallback）；仅当老实验配置仍使用 `cell.agents_template` 时才调用 `run.py render-agents`。
- **退出前强制自检**：结束 `capture` 阶段前必须运行 `python3 <harness>/run.py preflight --request <request.json>` 并确认输出 `PREFLIGHT PASSED`（退出码 0），确保格式、哈希与契约问题在 1 秒内当场修复，绝不在跑完数小时 GPU 校验后因格式被控制器打回。

---

## 3. 精度门控与强制负对照校准

### 门控组成
1. **形状、dtype 与有限性**：输出形状和数据类型完全一致，且所有 rank（含空闲 rank）无 `NaN`/`Inf`。
2. **标定数值误差、MoE 路由跳变解耦与有效槽位 Top-K 重合率**：逐行与整批相对 L2 误差，配合 `atol + rtol * |ref|` 达标比例。对于包含离散 MoE top-k 路由的多层级联整层任务，BF16/FP16 的 1-ULP 级差异（如矩阵重分块或集合通信归约顺序变化）可能触发个别临界 token 切换专家、导致单行 rel-L2 尖峰；应将**算子数值正确性**（固定参考 `topk_ids` 测输出精度 + 单独校验 router logits 余弦/误差）与**多层级联统计门限**（如分位数/余弦门限而非单行最差值一票否决）解耦，将最终模型级等价性交由 E2E 语义质量门控把关。对于稀疏/Top-K 索引选择重合率门控，分母必须限定在参考输出的**有效非占位条目**（排除 `-1` 等超出 `seq_len` 的尾部填充槽），避免把短序列填充尾误算为选择偏差。
3. **边界完整性与非零 Rank/Offset 通用性**：全零输入行输出保持为 0；非写入区 KV/缓存与只读输入必须逐字节不变；调用候选前把只写输出缓冲预填为 `NaN` 防止漏写元素；对含 `local_expert_offset` / EP rank 偏移的算子增加非零 offset 门控，防止写死 rank 0。
4. **双态校验与 `rotate()` 锚点同步**：同时验证 **Eager 态** 与 **CUDA Graph 捕获 + `rotate()` 原地轮换输入后的回放**，杜绝缓存上次输出或绑死静态地址指针的作弊行为。若 `case.check()` 在对比实时 `ref` 之外还校验了引擎实录锚点输出（如实录整层 seam），`case.rotate()` **必须同步轮换或切换这些实录锚点张量**，否则轮换后的输出会与未轮换的旧锚点对拍，连 `reference.py` 自身都会误报失败。

### 标定与负对照纪律
- **先校准后定门限（严禁拍脑袋写死阈值）**：必须先跑完原始实录校准拿到各任务 `reference` 相对引擎实录的真实误差底噪（整层多段低精度累加底噪天然略高于单算子块），再将阈值严格锚定在**实测合法数值波动**与**最弱注入故障**之间并保留清晰安全余量。
- **冻结前两步快验（`--fail-fast` 冒烟优先）**：在跑全量 workload 的多轮噪声与负对照前，先用 `--max-workloads 2 --fail-fast`（或 `E2E_EVAL_FAIL_FAST=1`）对 1–2 条代表性用例（含多卡/padding 用例）做快速冒烟，秒级暴露图捕获、shape 或阈值错误，避免在必败配置上白耗数十分钟。
- **所有注入的负对照故障必须被拦截（`INCORRECT_NUMERICAL`）**：例如关闭 shared expert、`top-(k-1)` 路由、路由输出乘 `1.1x`、去掉 router bias、slot 偏移 1、错因果掩码、padding 越界写、丢失 rank partial。
- 严禁通过大幅放宽容差（如 50%–200%）掩盖 reference 与引擎未对齐的问题。一旦有负对照通过，必须先收紧门控或修好 reference 校准，再冻结任务。

---

## 4. Cell 执行、防作弊与 GPU 卫生规范

- **单流与无状态约束**：除非任务契约明确允许，候选算子必须严格在当前 stream 上执行，禁止新建额外 stream、禁止跨调用 event 软件流水线，也不得依赖调用次数或奇偶状态。
- **整层挂载全部上游块级结果（择优组合起步）**：每个 `layer` Cell 自动将所有通过的上游 `block.*` 结果（最优提交与 `candidates/` 下排名前 K 的通过候选）只读挂载到 `e2etool-seeds/`，并在 `ADDITIONAL.md` / `SEEDS.md` 写入固定引导清单。直接挑选并组合最优兼容块级内核起步，在此基础上叠加跨块与通信融合（严禁退回未优化 `reference.py` 而丢弃块级收益）；默认不要求提交 `inherited_seeds.json`（`gates.require_layer_seed_inheritance=false`）。
- **仅限 `forward()` 计算边界**：`block.*`、`layer`、`route` Cell 内禁止改写或外提推理框架的元数据准备、KV/页表规划或 Host 记账逻辑；所有优化严格限定在 `forward()` 计算与层内集合通信之内。
- **权重布局与显存纪律**：允许无损权重重排，但必须能在推理引擎加载阶段复现、跨 batch 宽度统一且不挤占 KV 显存；严禁按 batch 宽度私藏多份冗余权重副本。
- **后台 GPU 作业**：长耗时 GPU 评测应以独立日志后台运行，避免前端阻塞；严禁在已持卡的作业内嵌套申请卡锁（会导致死锁）。
- **锁与进程卫生**：GPU 锁统一采用全有或全无策略（不懒锁、不空占）；停进程按记录的 PID、容器名或端口精准终止，禁止宽泛 `pkill -f`；每次运行的编译缓存独立隔离。

---

## 5. 冻结前自检清单

- [ ] `reference` 运行引擎真实量化路径（非反量化慢速循环）。
- [ ] 仅用 2–3 组稳态 `DECODE` / `TARGET_VERIFY` 种子实录（>= 3 个不同层）完成参考校准，并离线排列组合真实张量生成全矩阵与 Padding 用例（零 `torch.randn`、不逐 case 反复重启服务）。
- [ ] Workload 契合算子类型（MoE 侧重 BS/路由；Attention 区分 `seq_len` 敏感 >= 5 种分布与固定宽度）。
- [ ] Padding 用例严格对齐推理框架真实的 CUDA Graph `capture_bs` 粒度、DP 同步语义与源码核实的填充常量（`0` / `1` / `-1` / scratch 槽位）。
- [ ] 长上下文 KV 回放在 Attention 与整层任务中均已将稀疏物理 page ID 压缩为稠密逻辑页池（`[0, N_used)` + 零值 scratch page）。
- [ ] `workload.jsonl` 前 4–6 行已排为最具代表性的 `--quick` 开发子集，且 `timings.csv`（`workload,baseline_ms,sol_ms`）已填好 2 轮基线耗时。
- [ ] 已运行 `eval.py --profile-smoke` 核实真实生产计算与通信内核（`top_kernels`，多卡任务强制非空且无未经核准的 `ncclDevKernel_*` 通信降级），且 `baseline_table.serving_profile_ms` 与真实 `r0.baseline` 偏差在 `gates.baseline_parity_bounds` 内。
- [ ] Eager 态与轮换输入后的 CUDA Graph 回放均通过冒烟与噪声标定（含只写输出 `NaN` 预填与非零 rank/offset 门控）。
- [ ] 100% 注入负对照均触发 `INCORRECT_NUMERICAL` 失败。
- [ ] 已记录并冻结 `TASK.md`（含精确语义与张量/scale 布局）、任务级 `ADDITIONAL.md`、`benchmarks_sha`、`evaluator_sha256` 与 `workload_ids`。
