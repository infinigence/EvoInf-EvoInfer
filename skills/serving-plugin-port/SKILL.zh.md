---
name: serving-plugin-port
description: 开源通用的推理框架外部插件开发与算子集成指南 —— 无侵入加载、零修改引擎的原版前向移植（流程 A）、调优算子与整层内核的安全接入及回退保护（流程 B），以及 GPU 锁与显存治理。English copy: SKILL.md.
---

# 推理插件：原版前向移植与调优算子集成

> 英文版：[SKILL.md](SKILL.md)  
> 关联指南：`kernel-task-tuning`（任务构建与精度门控）、`serving-plugin-testing`（端到端测速与精度验证）。

## 适用场景

在为推理框架开发外部模型插件（`discover`、`capture` 阶段，可参考 [Achievement](../../achievement/README.zh-CN.md)）或将权威最优算子/整层内核回接至推理服务（`integrate` 阶段）时使用本指南。

### 占位符约定
- `<plugin>`：外部模型插件仓库路径。
- `<pkg>`：插件仓库内的 Python 包名。
- `<PREFIX>`：插件环境变量前缀（例如 `MYMODEL_`）。
- `<optimizer>`：算子优化器仓库快照。
- `<experiment>`：外部实验配置目录。
- `<lockdir>`：宿主机共享 GPU 锁目录。

---

## 1. 不可妥协的原则

1. **绝不修改上游推理引擎源码**：所有模型覆盖、适配器与引入的内核代码都留在 `<plugin>` 内部；引入的内核目录除包内相对导入改写外逐字保持原样。
2. **逐算子可开关**：每个新接入的算子或整层角色必须由独立环境变量控制（新接入实验角色默认 **OFF**），支持无需改代码即可随时开关或回退。
3. **严格的 GPU 锁规范**：所有 GPU 作业（服务、测试、录制脚本）必须申请宿主机共享 GPU 锁（见 §5）。

---

## 2. 插件加载与真原生基线

主流推理框架通常提供两条独立的扩展通道：
1. **模型类覆盖**：导出与上游同名的模型子类（含主模型与投机 draft 模型），自动继承权重加载、量化后处理、KV 缓存池、并行元数据与 CUDA Graph runner。
2. **引擎生命周期 Entry-Point**：通过显式环境变量保护的可选钩子（分配器、graph runner 包装、投机 worker 钩子等）。
3. **真原生基线原则**：测量未改动原版基线时，必须同时关闭**全部**插件 entry-point 并取消外部模型包覆盖。仅将插件融合开关设为 `0` 只能测试路由开销，**不能**当作真原生基线。

### 容器与启动卫生
- 为每个插件隔离独立的容器 `HOME`（或显式关闭 entry-point 并用 `PYTHONPATH=<plugin>`），防止多插件互相干扰；模型权重只读挂载，各对比臂使用独立编译缓存目录。
- 启动脚本参数化 `ROUTE=ours|stock`、`PORT`、`MAX_CONTEXT_LEN`、`MAX_BATCH_SIZE` 与 `MEM_FRACTION`；向容器内执行命令时显式传入环境变量，并从待测代码目录启动。
- 启动服务时监听健康检查接口（`/health_generate` 或 `/health`），同时配置日志静默超时与总超时；停止服务必须**按端口精准终止**（`SIGTERM` → 排空 → `SIGKILL` → 确认端口关闭）后再释放 GPU 锁。

---

## 3. 推荐插件骨架

- `config.py`：在模型加载期断言 checkpoint 架构常量（总层数、每层注意力变体、dense/sparse 层划分、head 数、page size、draft token 数）与并行组状态。
- **模型子类**：
  - 在**量化后处理之后、CUDA Graph 捕获之前**的钩子里绑定算子（幂等且所有 rank 按相同顺序集合调用）。
  - 如需释放或重排权重显存，必须在 `load_weights` 阶段、调度器估算 KV 缓存池之前完成。
- `fused/__init__.py`：维护 `ROLES`、`REGISTRY`、`OPERATORS` 与一次性解析的策略对象（`<PREFIX>_FUSED=0` 总开关、`<PREFIX>_FUSED_<ROLE>=0` 单角色开关、`<PREFIX>_OP_<ROLE>=<name>`、`<PREFIX>_ROUTE_CHECK=1`、`<PREFIX>_CAPTURE_DIR`）。整层角色优先绑定，单卡角色自动跳过已被整层接管的层。
- `ops/__init__.py`：采用实例级 `forward` 替换以保留 `isinstance` 语义；适配器分发钩子（如 `try_run(...)`）在遇到不支持的情况时返回 `None`，平滑回退至原版前向。

---

## 4. 流程 A —— 原版前向移植

**目标**：所有融合槽位为空时，并发 1 greedy 解码输出与原版服务**逐 token 一致**。

1. 对照目标版本推理引擎源码，完整复现全部 forward mode（`EXTEND`/chunked prefill、`DECODE`、`TARGET_VERIFY`、`IDLE`）与跨层状态传递（残差、共享路由状态、padding 裁剪、末层 norm）。
2. 通过 `check_shape()` 对不支持的并行模式或运行参数平滑回退至原版实现。
3. 通过容器内 CPU 单测后，与真原生服务做并发 1 greedy 输出比对（逐字一致），并确认 route-check 日志在所有模式与已捕获 graph 宽度均有命中。
4. **通信分析**：对新并行布局实测（而非猜测）每个 rank、每个 phase 的集合通信调用点，明确单卡块契约（例如 MoE 是否返回 reduce-scatter 前的 TP partial）与整层融合边界。
5. **录制钩子与推理引擎版本强绑定**：在插件自带的调试/录制脚本头部明确标注所适配的推理引擎及版本号。由于不同引擎或同一引擎不同版本之间的模块 `forward()` 参数签名、Batch 元数据字段、残差载体结构与 KV 池属性可能变化，切换版本或更换推理引擎时严禁盲目复用旧录制钩子——应由 capture agent 先阅读目标环境的推理引擎源码，重写或适配录制钩子（使用 `*args, **kwargs` 透传、`getattr` 回退，并在保存回调加 `try/except` 防止打崩推理 worker）。

---

## 5. GPU 锁与进程卫生

- 宿主机文件锁（`<lockdir>/gpu-N.lock`）采用全有或全无方式申请：争抢失败时立即释放已持部分锁并重试；不空占锁，启动服务前确认目标卡显存 < 1 GiB。
- 按端口、记录的 PID 或容器名精准停服，并等待端口完全释放后再退出锁脚本；禁止宽泛 `pkill -f`。
- 严禁修改正在后台执行的 shell 脚本（应运行冻结副本）。

---

## 6. 流程 B —— 集成调优算子与整层内核

1. **审计选优**：从优化器权威账本中挑选**合规且全量通过**的最优提交；剔除违背单流/无状态约束（如跨调用软件流水线）、边界宽度/padding 失败，或在 `layer` 阶段遗漏已通过上游 `block.*` 优胜算子（`inherited_seeds` 审计）的提交。
2. **原样引入**：拷贝至 `<pkg>/fused/<family>/<name>/`（仅将同级导入改写为包内相对导入），并写入 `VENDORED_FROM.txt`（记录 task ID、submission ID、commit SHA、几何平均加速比、逐文件 SHA-256 及显存/stream 假设）。
3. **适配器绑定（仅限 `forward()` 计算范围）**：
   - 绑定期直接引用引擎后处理后的权重（必要时 `.detach()`），严格断言 shape、dtype、连续性与 scale 布局，并全 rank 同序调用一次 `prepare`。
   - 热路径严格保持原模块的入参与返回契约；原样复用框架已准备好的前向元数据张量（**不改写**框架元数据规划/记账逻辑，也**不在**自定义 `forward()` 包装内额外重复构造每层元数据）；遇到不支持的 mode、行数、autotune 空跑、dtype 或非连续张量一律返回 `None` 平滑回退。
   - 单卡算子保留框架集合通信；整层算子按相同 stream 顺序接管整层通信，并在提交前**强制做集合通信对账审计**：逐一检查引入的整层 kernel 内所有通信调用，严禁在原版引擎已使用快通信（如 `k3_ar_fusion`、`all_reduce_low_sm`、`custom_all_reduce`、FlashInfer MNNVL `decode_cp_a2a_alltoall`）时于热路径残留慢速 `dist.all_reduce` / `dist.all_to_all_single`（NCCL `RING_LL`），必须接回引擎原生快通信或严格更快的融合通信。
4. **Batch 门控与 CUDA Graph 预编译**：支持小宽度门控（`<PREFIX>_MIN_BS` 以下回退原生）；所有需捕获的 graph 宽度必须在 CUDA Graph 捕获前使用真实输入 eager 预编译完成（严禁在图捕获中触发首次编译）。
5. **权重布局与显存控制**：关闭仅用于离线评测的冗余权重副本；如使用权重重排，必须在 `load_weights` 阶段释放原权重副本并做逐 bit 等价校验。
6. **强制真机起服冒烟验证（< 10 分钟）**：**严禁仅凭离线单测就宣告集成完成。** 在提交或结束 `integrate` 之前，必须使用候选最终 `launch_argv` 在完整并行布局下真实拉起推理服务，确认健康接口返回 `200`、真实 decode/verify 请求正常响应，且路由计数显示 `served > 0`、无绑定期异常（如跨内核模块符号缺失或 `@staticmethod`/`@classmethod` 适配器绑定错误等仅在全 rank 真机绑定时才暴露的胶水 bug）。同时确认 `<PREFIX>_ROUTE_CHECK=1` 在所有目标层和模式触发、CUDA Graph 捕获与回放无死锁、显存峰值在预算内、关闭回退开关能干净恢复原生行为、满并发突发能平滑排空至各小宽度，随后转入 `serving-plugin-testing`。
