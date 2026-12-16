# semantic-v1: e2e quality probe cases

> 中文版：[README.zh.md](README.zh.md)

This directory holds the builder and default inputs for the e2e quality probe case set
(`cases.jsonl` + `cases.lock.json`) defined by [docs/QUALITY-SPEC.md](../../docs/QUALITY-SPEC.md).
Each case carries clear meaning, so the probe compares two serving builds on semantic
equivalence (plus deterministic accuracy on `qa_choice`) instead of byte identity.

By default, `semantic-v1` builds **48 GPQA-Diamond (`qa_choice`)** cases in the `short` bucket.
You can freely extend or replace the suite with your own long-context, multilingual, or
domain-specific datasets via `--extra-jsonl`.

## Default bucket & extensible buckets

| bucket | default token range | built-in cases | purpose |
|---|---|---|---|
| `short` | 400–1600 | 48 GPQA-Diamond `qa_choice` (en) | graduate-level science reasoning with a checkable letter (`ANSWER: <letter>`); deterministic accuracy check per arm |
| `mixed` | 7000–9400 | *(user-supplied via `--extra-jsonl`)* | optional long-context `passage_qa` / `open_gen` / `qa_choice` cases |

Token ranges live in `build.json`. You can pass a custom `--config my_build.json` to widen
bucket ranges or add any extra bucket names (e.g., `long`, `code`, `domain`) for your own
datasets.

## Files

- `gpqa_ids.txt` lists the 48 selected GPQA-Diamond Record IDs.
- `build.json` defines bucket token ranges, the default GPQA count, probe settings written
  into `cases.lock.json`, and the token margin used by `--select-gpqa`.
- `build_cases.py` builds and locks `cases.jsonl` + `cases.lock.json` in three modes:
  - **Default**: 48 GPQA-Diamond `short`/`qa_choice` cases (`--gpqa-jsonl`).
  - **GPQA + custom datasets**: pass one or more `--extra-jsonl <custom.jsonl>` flags alongside
    `--gpqa-jsonl`.
  - **Custom datasets only**: pass `--extra-jsonl <custom.jsonl>` without `--gpqa-jsonl`.
  Before writing, it runs `e2e_harness.quality.lint_cases` (imported from `harness/`) and
  refuses to write a set with any violation.

## Why GPQA questions are not in git

GPQA asks that its questions not be republished in plain text (the canary string in every
record). Git therefore holds only the Record IDs (`gpqa_ids.txt`) and the build script. The
build reads the GPQA file at build time and writes `cases.jsonl` outside the repository.

GPQA selection: records ordered by sha256 of the Record ID, the first 48 whose prompt falls in
the `short` range with 25 tokens of margin at each edge. Most bare GPQA-Diamond questions are
under 400 tokens, so the prompt appends a fixed answering instruction naming the record's domain
and subdomain and asking for a final line `ANSWER: <letter>`. Options are shuffled with
`random.Random(int(sha256(record_id)[:16], 16))`. `--select-gpqa` reruns this selection for a
different tokenizer and rewrites `gpqa_ids.txt`.

## Build

Needs Python with `transformers` and the served model's tokenizer (CPU only). `input_tokens` is
computed as `len(tokenizer.apply_chat_template(messages, add_generation_prompt=True,
tokenize=True, **chat_template_kwargs))`. Pass the same `--chat-template-kwargs` that the probe
sends, because the lock records them and the probe replays them.

### 1. Default: GPQA-Diamond (48 cases)

Fetch GPQA-Diamond outside the repository, then build:

```bash
curl -m 120 -sL "https://www.modelscope.cn/api/v1/datasets/AI-ModelScope/gpqa_diamond/repo?Revision=master&FilePath=train.jsonl" \
    -o "$INPUTS/gpqa_diamond_train.jsonl"

python3 build_cases.py \
    --tokenizer "$TOKENIZER_DIR" \
    --chat-template-kwargs '{}' \
    --gpqa-jsonl "$INPUTS/gpqa_diamond_train.jsonl" \
    --out "$BUILD"
```

### 2. Add your own datasets (`--extra-jsonl`)

Prepare one or more JSONL files where each line follows [docs/QUALITY-SPEC.md](../../docs/QUALITY-SPEC.md)
(`input_tokens` is computed automatically for your tokenizer, so you may omit it):

```json
{"id": "custom-001", "bucket": "mixed", "category": "passage_qa", "lang": "en", "source": "my-corpus/v1#doc-001", "messages": [{"role": "user", "content": "<your passage and question>"}], "expected": {"type": "key_facts", "facts": [{"fact": "key claim", "evidence": "verbatim substring in content"}]}}
{"id": "custom-002", "bucket": "mixed", "category": "open_gen", "lang": "zh", "source": "my-corpus/v1#doc-002", "messages": [{"role": "user", "content": "<your long prompt>"}], "expected": {"type": "rubric", "rubric": "scoring criteria for blind judge"}}
```

Merge with GPQA-Diamond (repeatable `--extra-jsonl`):

```bash
python3 build_cases.py \
    --tokenizer "$TOKENIZER_DIR" \
    --chat-template-kwargs '{}' \
    --gpqa-jsonl "$INPUTS/gpqa_diamond_train.jsonl" \
    --extra-jsonl "$INPUTS/custom_long_cases.jsonl" \
    --out "$BUILD"
```

Or build **solely** from your own dataset(s) (omit `--gpqa-jsonl`):

```bash
python3 build_cases.py \
    --tokenizer "$TOKENIZER_DIR" \
    --chat-template-kwargs '{}' \
    --extra-jsonl "$INPUTS/custom_cases.jsonl" \
    --config "$INPUTS/custom_build.json" \
    --out "$BUILD"
```

### 3. Building inside an offline serving container

If your tokenizer only loads inside the serving container, mount the repo (for `harness/`) and
run off-network on CPU:

```bash
<container-runtime> run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$DATA:$DATA" -v "$REPO:$REPO" -w "$REPO/datasets/semantic-v1" \
    --entrypoint python3 <serving-image> \
    build_cases.py --tokenizer "$TOKENIZER_DIR" --chat-template-kwargs '<json>' \
    --gpqa-jsonl "$INPUTS/gpqa_diamond_train.jsonl" --out "$BUILD"
```

A rebuild from identical inputs, tokenizer, and kwargs reproduces `cases.jsonl` byte for byte
(verify against `cases_sha256` in `cases.lock.json`).
