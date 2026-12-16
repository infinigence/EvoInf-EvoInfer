# `semantic-v1`：端到端语义质量探针数据集

> English version: [README.md](README.md)

本目录保存端到端质量探针（Quality Probe）用例集（`cases.jsonl` + `cases.lock.json`）的默认配置与构建脚本，行格式、锁文件与盲评规则详见 [../../docs/QUALITY-SPEC.zh.md](../../docs/QUALITY-SPEC.zh.md)。每条用例均具有明确语义，用于比较两套推理构建的语义等价性（以及 `qa_choice` 的确定性准确率），而非逐字节一致。

默认仅内置 **48 条 GPQA-Diamond（`qa_choice`）** 短上下文用例；你可以通过 `--extra-jsonl` 随时追加或替换成自己的长上下文、多语种或业务领域测试集。

## 默认桶与可扩展桶

| 桶名 | 默认 token 区间 | 内置用例 | 用途 |
|---|---:|---|---|
| `short` | 400–1600 | 48 条 GPQA-Diamond `qa_choice`（英） | 研究生级科学推理单选（末行 `ANSWER: <letter>`），支持按臂确定性核验准确率 |
| `mixed` | 7000–9400 | *（由用户通过 `--extra-jsonl` 自行提供）* | 可选长上下文 `passage_qa` / `open_gen` / `qa_choice` 用例 |

token 区间配置在 `build.json` 中。如需调整区间或新增桶名（如 `long`、`code`、`domain`），复制一份并通过 `--config my_build.json` 传入即可。

## 文件说明

- `gpqa_ids.txt`：选中的 48 条 GPQA-Diamond Record ID 列表（遵循 GPQA 防泄题要求，仓库仅保存 ID 与构建脚本，不存明文题目）。
- `build.json`：桶 token 区间、默认 GPQA 数量配额、锁文件 probe 参数以及 `--select-gpqa` 边界余量。
- `build_cases.py`：构建并校验 `cases.jsonl` 与 `cases.lock.json`，支持三种用法：
  - **默认模式**：仅构建 48 条 GPQA-Diamond `short`/`qa_choice` 用例（`--gpqa-jsonl`）。
  - **GPQA + 自定义测试集**：在 `--gpqa-jsonl` 基础上附加一个或多个 `--extra-jsonl <custom.jsonl>`。
  - **纯自定义测试集**：省略 `--gpqa-jsonl`，仅传 `--extra-jsonl <custom.jsonl>`。
  写出前自动调用 `e2e_harness.quality.lint_cases` 检查，任何规则不满足均拒绝落盘。

## 构建方法

仅需 CPU、Python、`transformers` 及被测模型的 tokenizer（输出目录放在本仓库之外）。`input_tokens` 按 `len(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, **chat_template_kwargs))` 计算；`--chat-template-kwargs` 须与线上探针保持一致。

### 1. 默认构建：GPQA-Diamond（48 题）

先将 GPQA-Diamond 下载到仓库外，再运行构建脚本：

```bash
curl -m 120 -sL "https://www.modelscope.cn/api/v1/datasets/AI-ModelScope/gpqa_diamond/repo?Revision=master&FilePath=train.jsonl" \
    -o "$INPUTS/gpqa_diamond_train.jsonl"

python3 build_cases.py \
    --tokenizer "$TOKENIZER_DIR" \
    --chat-template-kwargs '{}' \
    --gpqa-jsonl "$INPUTS/gpqa_diamond_train.jsonl" \
    --out "$BUILD"
```

### 2. 添加自己的测试集（`--extra-jsonl`）

准备一个或多个 JSONL 文件，每行遵循 [../../docs/QUALITY-SPEC.zh.md](../../docs/QUALITY-SPEC.zh.md)（`input_tokens` 会按目标 tokenizer 自动重算，可省略）：

```json
{"id": "custom-001", "bucket": "mixed", "category": "passage_qa", "lang": "en", "source": "my-corpus/v1#doc-001", "messages": [{"role": "user", "content": "<长文与问题>"}], "expected": {"type": "key_facts", "facts": [{"fact": "关键事实", "evidence": "必须原字出现在 content 中的证据子串"}]}}
{"id": "custom-002", "bucket": "mixed", "category": "open_gen", "lang": "zh", "source": "my-corpus/v1#doc-002", "messages": [{"role": "user", "content": "<长文本生成题目>"}], "expected": {"type": "rubric", "rubric": "供盲评裁判使用的评分要点"}}
```

与 GPQA-Diamond 合并构建（`--extra-jsonl` 可重复多次）：

```bash
python3 build_cases.py \
    --tokenizer "$TOKENIZER_DIR" \
    --chat-template-kwargs '{}' \
    --gpqa-jsonl "$INPUTS/gpqa_diamond_train.jsonl" \
    --extra-jsonl "$INPUTS/custom_long_cases.jsonl" \
    --out "$BUILD"
```

或**完全使用自己的测试集**（省略 `--gpqa-jsonl`）：

```bash
python3 build_cases.py \
    --tokenizer "$TOKENIZER_DIR" \
    --chat-template-kwargs '{}' \
    --extra-jsonl "$INPUTS/custom_cases.jsonl" \
    --config "$INPUTS/custom_build.json" \
    --out "$BUILD"
```

### 3. 在离线推理容器内构建

如果 tokenizer 仅能在推理容器内加载，可将仓库与数据目录挂载进离线无卡容器执行：

```bash
<container-runtime> run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$DATA:$DATA" -v "$REPO:$REPO" -w "$REPO/datasets/semantic-v1" \
    --entrypoint python3 <serving-image> \
    build_cases.py --tokenizer "$TOKENIZER_DIR" --chat-template-kwargs '<json>' \
    --gpqa-jsonl "$INPUTS/gpqa_diamond_train.jsonl" --out "$BUILD"
```

相同输入、tokenizer 与参数重建出的 `cases.jsonl` 逐字节完全一致，可直接核对 `cases.lock.json` 中的 `cases_sha256`。
