# 端到端（E2E）验收规范：套件、质量探针、尾延迟门控与站点配置

> English version: [QUALITY-SPEC.md](QUALITY-SPEC.md)

`python -m e2e_harness.accept` 用于裁决候选推理代码树（B）能否替代冻结基线树（A）。它在真实服务上运行配对交错的 A/B 会话、每轮会话附带语义质量探针，并调用控制器自有的 `validate_result` 与 `compare` 完成裁决。所有与站点相关的事实（服务启停命令、API、矩阵、显存采样、用例文件、裁判、门控与套件）均由站点配置文件提供，模板见 [../examples/accept-site.example.json](../examples/accept-site.example.json)。

```bash
python -m e2e_harness.accept --site site.json --lint
python -m e2e_harness.accept --site site.json --suite fast \
    --baseline-repo A --candidate-repo B --out RUN [--order ABBA|BAAB]
python -m e2e_harness.accept --site site.json --suite full \
    --baseline-repo A --candidate-repo B --out RUN [--request req.json --write-result result.json]
python -m e2e_harness.accept --site site.json --judge-only RUN
```

## 为什么采用语义质量与中位数尾延迟

批处理解码本身不是逐 bit 可复现的：即便在同一台服务进程里，同一波次发送相同 prompt 也可能产出略有差异的文本，后续波次与首波同样如此。双臂之间无法要求逐字节一致，因此质量必须由盲评 Agent 比较语义，并以基线对照自身（A1 对 A2）的噪声下界作为标尺。Prompt 必须承载清晰语义，重复填充文本只能测出模型对垃圾输入的反应。

尾延迟同理：单次 A/B 样本两两比对会在相当比例的配对上把基线自己误判为失败；对重复轮次取中位数、再跨用例取几何平均在 A/A 下才稳定（详见下文尾延迟门控）。

## 会话顺序

一次会话对应一次独立起服。`ABBA` 依次运行 A1、B1、B2、A2；`BAAB` 依次运行 B1、A1、A2、B2。前两次会话按站点矩阵正序遍历，后两次按反序遍历。每次会话对每个矩阵项先跑 `perf.warmup_waves` 个不计时预热波次，再跑 `perf.waves` 个计时波次，最后执行一次语义质量探针。

## 质量用例格式（`cases.jsonl`，每行一个 JSON 对象）

```json
{
  "id": "gpqa-recxxxx" | "custom-001-q1" | ...,      // 唯一标识，[a-z0-9-]+
  "bucket": "short" | "mixed" | ...,                 // 在 lock 文件中声明的桶名
  "category": "qa_choice" | "passage_qa" | "open_gen",
  "lang": "en" | "zh",
  "source": "<文本来源及修订版本>",
  "messages": [{"role": "user", "content": "..."}],  // 仅包含一条 user 消息
  "input_tokens": 8013,                              // 用被测模型 tokenizer 对 chat 模板结果计数的 token 数
  "expected": {"type": "choice", "answer": "C"}
            | {"type": "key_facts", "facts": [{"fact": "...", "evidence": "<messages[0].content 中的逐字子串>"}]}
            | {"type": "rubric", "rubric": "..."}
}
```

`python -m e2e_harness.quality lint CASES --lock LOCK` 强制检查以下全部规则：

- `qa_choice`：`expected.type == "choice"`，答案在 A–D，且 prompt 包含 `A. ` 到 `D. ` 选项并要求末行输出 `ANSWER: <letter>`。
- `passage_qa`：`key_facts` 含 1–4 条事实，每条 `evidence` 必须原字出现在 user 文本中。
- `open_gen`：非空 `rubric`。
- 拒绝低信息熵文本：zlib 压缩比 `len(zlib.compress(utf8)) / len(utf8)` 必须 >= 0.20（自然文本通常在 0.35–0.55），且任意单行重复不得超过 3 次。
- `input_tokens` 落在 lock 指定的桶区间内；ID 与 prompt 均唯一；每个桶的用例数精确等于 lock 中的 `n`。

通用参考数据集及构建器见 [../datasets/semantic-v1/README.zh.md](../datasets/semantic-v1/README.zh.md)。

## 锁文件（`cases.lock.json`）

```json
{
  "cases_sha256": "<cases.jsonl 字节 sha256>",
  "n": {"short": 64, "mixed": 64},
  "buckets": {"short": {"min": 400, "max": 1600}, "mixed": {"min": 7000, "max": 9400}},
  "tokenizer": {"path": "<tokenizer 目录>", "how": "<input_tokens 计数方式>"},
  "chat_template_kwargs": {},
  "probe": {"max_tokens": 1024, "temperature": 0, "concurrency": 32},
  "sources": {"...": "..."},
  "built_at": "YYYY-MM-DD"
}
```

质量探针与性能波次分别携带各自锁文件里的 `chat_template_kwargs`，确保线上发送的 prompt 与计数时完全一致。

## 站点配置字段说明

`accept.load_site` 一次性解析站点配置并在发现非法字段时立即报错。`quality` 下的相对路径相对于站点配置文件所在目录解析。

| 字段 | 含义 |
|---|---|
| `name` | 路径安全的站点名；会话命名为 `<name>-ab-<a1\|a2\|b1\|b2>` |
| `server.start_argv` | 启动单个服务的命令数组，必须含 `{repo}`，可用 `{name}`、`{port}`、`{arm}`（`A` 或 `B`）及 `{arm_args}` |
| `server.arm_args` | 可选 `{"A": [...], "B": [...]}` 双臂专属参数列表（如各自的 `-e VAR=VAL` 环境变量开关），在 `server.start_argv` 的 `{arm_args}` 处展开，干净隔离原生基线 A 与候选 B |
| `server.arm_dirs` | 可选绝对路径模板（含 `{arm}`），每次起服前自动创建，用于隔离双臂编译/JIT 缓存，防止 B 吃到 A 预热的缓存 |
| `server.stop_argv` | 可选停服清理命令（起服前与会话结束后执行，如强制删除命名容器） |
| `server.coverage_argv` | 可选会话末路由覆盖探针（可用 `{repo}`、`{name}`、`{port}`、`{arm}`、`{log}`），输出 JSON `{route_hits, fallback_rate}`（或 `{fallbacks, total_calls}`），用于主动强制执行 `max_fallback_rate` 与候选 `route_hits` |
| `server.port`、`health_path`、`ready_timeout_s` | 就绪检查：轮询 `GET base_url + health_path` 至 200（默认 `/health`、900 秒）；进程提前退出则立即失败 |
| `api.base_url`、`api.served_model` | OpenAI 流式 `/v1/chat/completions` 基地址（支持 `{port}`）与请求 `model` 字段 |
| `perf.max_tokens`、`perf.extra_body` | 性能请求生成长度与附加请求体（如 `temperature: 0`、`ignore_eos: true`；禁止覆盖 `model`/`messages`/`max_tokens`/`stream`/`stream_options`） |
| `perf.warmup_waves`、`perf.waves` | 每会话每矩阵项的不计时预热波次与计时波次（默认 2 和 3）；`waves` 即门控 `repeats` |
| `perf.pool`、`perf.pool_lock` | 性能专用 Prompt 池及其锁文件（相对路径按站点文件解析） |
| `matrix` | `{id, batch, bucket}` 或 `{id, batch, composition}` 列表 |
| `memory.argv` | 可选显存采样命令（每行输出一张卡的已用 MiB，波次期间每秒采样一次）；缺失时 `peak_memory_gb` 为 null 并将 `max_peak_memory_gb` 记入 `gates_not_enforced` |
| `quality.cases`、`lock`、`judge` | 语义用例文件、锁文件与盲评裁判配置 |
| `gates` | 覆盖 `config.DEFAULT_GATES` 的站点门槛（拒绝未知字段与直接覆写 `repeats`） |
| `suites` | `{name: {matrix: [ids] \| "all", quality_per_bucket: int \| "all", quality_concurrency?: int}}`；必须定义 `fast` 与 `full`，其中 `full` 必须为 `"all"`/`"all"` |
| `deployment` | 可选自由描述字段，写入部署契约（权重、并行布局、镜像等） |

`--lint` 以及每次正式起服前都会校验性能 Prompt 池、各套件的 `quality_per_bucket` 容量以及裁判命令 `argv[0]` 的可执行性。

## 性能 Prompt 池（Perf Pool）

性能波次绝不复用质量用例。`perf.pool` 为 JSONL，每行含 `{id, bucket, prompt_tokens, messages}`；`perf.pool_lock` 格式如下：

```json
{"pool_sha256": "<pool.jsonl 字节 sha256>",
 "buckets": {"ctx1k": {"min": 900, "max": 1300}},
 "chat_template_kwargs": {}}
```

单次会话内，每条性能请求（含预热波次）都使用互不相同的 prompt，防止带 prefix cache 的服务命中缓存虚高测速。因为每次会话都会重启服务，A1、B1、B2、A2 执行同一份排期，实现逐 prompt 精准配对。

每波次记录 `prompt_tokens` 与 `cached_tokens`（取自 `usage.prompt_tokens_details.cached_tokens`）。`compare` 统计每条请求超出 `gates.allowed_prefix_tokens`（默认 0，用于覆盖 chat 模板公共系统前缀）的缓存 token 占比，超过 `max_cache_hit_rate`（默认 0.05）即判该用例无效。`decision.cache_hit_rates` 记录扣除容忍前缀后的命中率，`decision.raw_cache_hit_rates` 记录原始命中率。

## 套件（Suites）与 Campaign 集成（`--request`）

- 只有 `full` 套件产出最终验收裁决（`"final": true`）；`fast` 套件用于轮次快速筛选（`"final": false`，并在 `winner.json` 与 `report.md` 标注待 `full` 终验）。
- 在 `campaign.json` 中接入：
  ```json
  {"agent": {"stage_commands": {"e2e": ["python3", "-m", "e2e_harness.accept",
    "--site", "/abs/site.json", "--suite", "fast", "--request", "{request}"]}}}
  ```
- 传入 `--request` 时，压测矩阵以 `request["matrix"]` 为准。每条请求用例必须在站点 `matrix` 中有同名条目且 `batch` 匹配（`batch_scope == "per_dp_rank"` 时同时允许匹配单 rank 的 `batch_size` 或全局并发 `batch_size * dp`）。套件此时仅控制质量探针的 `quality_per_bucket`。

## 盲评裁判与质量裁决

- 配对：`AA = (A1, A2)`；`AB = (A1, B1)` 与 `(A2, B2)`。裁判完全盲评：隐藏臂标签、随机左右顺序、打乱混排 AA 与 AB。
- 裁判使用固定模型与固定提示词文件（记录 SHA-256），每对返回严格 JSON `{"pair_id", "verdict": "same"|"minor"|"different", "reason"}`，其中 `same` 与 `minor` 计为等价；缺失或非法 JSON 均判错。
- 确定性检查（无需 LLM）：`qa_choice` 的 `ANSWER: X` 抽取准确率、截断率（`finish_reason == "length"`）以及退化输出检测（空输出或 zlib 压缩比 < 0.10）。
- 设 `d = gates.max_quality_drop`，当且仅当同时满足以下条件时质量通过：`r_ab >= r_aa - d`、`acc_B >= acc_A - p/100`、`trunc_B <= trunc_A + d`、`degenerate_B <= degenerate_A`（其中 `p = gates.max_accuracy_drop_pp`，未配时默认 `100 * d`）。

## 性能与尾延迟门控（`evidence.compare`）

- **速度指标**：由 `gates.speed_metric` 指定（`throughput`、`tpot` 或 `round_ms`）。各用例比值按“> 1 为更快”统一口径；全矩阵几何平均需 `>= min_speedup`，单用例需 `>= 1 - max_case_regression`，重复稳定性需 `<= max_cv`。
- **投机解码（MTP/EAGLE）**：当服务端 `/metrics` 暴露以 `spec_verify_calls_total` 结尾的计数器时，自动记录 `verify_calls`、`accept_len` 与 `round_ms`；开启投机解码时推荐使用 `speed_metric: round_ms` 并配合基于 A/A 标定的 `max_accept_len_shift`。
- **尾延迟门控**（`ttft_p99_ms`、`tpot_p99_ms`）：几何平均 `<= 1 + max_ttft_regression`（或 `max_tpot_regression`），且单用例 `<= 1 + max_case_tail_regression`（默认 0.15），防止均值掩盖个别长尾退化。
- **绝对上限**：`error_rate <= max_error_rate`、`fallback_rate <= max_fallback_rate`、`peak_memory_gb <= max_peak_memory_gb`；未配置或未采集到的项明确列在 `decision.gates_not_enforced` 中，绝不静默当成通过。

## 运行目录产物

运行目录下包含：`raw/meta.json`、`raw/A1.json`..`raw/B2.json`、`<session>.server.log`、`quality.json`、`e2e-result.json`、`decision.json`（裁判批次连续失败两次会中止并保留 `judge-failure.json`）。`--judge-only RUN` 可在不重启服务的情况下，直接基于 `raw/` 重算 `quality.json` 与 `decision.json`。
