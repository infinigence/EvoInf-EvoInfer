# e2e acceptance: suites, quality probe, tail gate, site config

> 中文版：[QUALITY-SPEC.zh.md](QUALITY-SPEC.zh.md)

`python -m e2e_harness.accept` decides whether a candidate serving tree (B) may replace a frozen
baseline tree (A). It runs matched, interleaved A/B sessions on real servers, a semantic quality
probe in every session, and the harness's own `validate_result` + `compare`. Every fact about the
site (server command, API, matrix, memory sampler, case files, judge, gates, suites) comes from a
site config. `examples/accept-site.example.json` is a template.

```bash
python -m e2e_harness.accept --site site.json --lint
python -m e2e_harness.accept --site site.json --suite fast \
    --baseline-repo A --candidate-repo B --out RUN [--order ABBA|BAAB]
python -m e2e_harness.accept --site site.json --suite full \
    --baseline-repo A --candidate-repo B --out RUN [--request req.json --write-result result.json]
python -m e2e_harness.accept --site site.json --judge-only RUN
```

## Why semantic quality and median tails

Batched decode is not bit-reproducible. Inside one server, the same prompt in one wave can yield
several different texts, and later waves differ from the first. Byte identity between arms can
never hold, so quality is judged by an agent that compares meaning, held to the noise floor that
the baseline shows against itself (A1 against A2). Prompts must carry clear meaning: a
repeated filler prompt only measures what the model does with junk.

Tail latency has the same problem. Comparing single A/B sample pairs flags the baseline against
itself on a large share of pairs, so no candidate can pass. Medians over repeats and a geomean over
cases are stable under A/A; see the tail gate below.

## Session order

A session is one server start with one tree. `ABBA` runs A1, B1, B2, A2; `BAAB` runs B1, A1, A2,
B2. The first two sessions walk the suite's matrix in site order and the last two in reverse.
Every session runs, per matrix entry, `perf.warmup_waves` unmeasured waves and then
`perf.waves` measured waves, and then the quality probe once.

## Case row (`cases.jsonl`, one JSON object per line)

```json
{
  "id": "gpqa-recxxxx" | "custom-001-q1" | ...,      // unique, [a-z0-9-]+
  "bucket": "short" | "mixed" | ...,                 // a bucket named in the lock
  "category": "qa_choice" | "passage_qa" | "open_gen",
  "lang": "en" | "zh",
  "source": "<where the text comes from, with a revision>",
  "messages": [{"role": "user", "content": "..."}],  // exactly one user message
  "input_tokens": 8013,                              // the served tokenizer over the chat-templated messages
  "expected": {"type": "choice", "answer": "C"}
            | {"type": "key_facts", "facts": [{"fact": "...", "evidence": "<verbatim substring of messages[0].content>"}]}
            | {"type": "rubric", "rubric": "..."}
}
```

`python -m e2e_harness.quality lint CASES --lock LOCK` enforces every rule below:

- `qa_choice` => `expected.type == "choice"`, answer in A-D, and the prompt contains lines
  `A. ` .. `D. ` and instructs the model to end with a final line `ANSWER: <letter>`.
- `passage_qa` => `key_facts`, 1-4 facts, every `evidence` is a verbatim substring of the user content.
- `open_gen` => `rubric` (non-empty).
- No low-information prompt: the zlib ratio `len(zlib.compress(utf8)) / len(utf8)` must be at
  least 0.20 (natural text is about 0.35-0.55), and no line may repeat more than 3 times.
- `input_tokens` inside the bucket range from the lock; ids unique; prompts unique.
- Each bucket has exactly the lock's `n` cases.

`datasets/semantic-v1/` is one such case set and its builder.

## Lock (`cases.lock.json`)

```json
{
  "cases_sha256": "<sha256 of cases.jsonl bytes>",
  "n": {"short": 64, "mixed": 64},
  "buckets": {"short": {"min": 400, "max": 1600}, "mixed": {"min": 7000, "max": 9400}},
  "tokenizer": {"path": "<tokenizer dir>", "how": "<how input_tokens was counted>"},
  "chat_template_kwargs": {},
  "probe": {"max_tokens": 1024, "temperature": 0, "concurrency": 32},
  "sources": {"...": "..."},
  "built_at": "YYYY-MM-DD"
}
```

The probe sends `chat_template_kwargs` from this lock and perf waves from the pool lock, so the served prompt is
the prompt whose tokens were counted.

## Site config

`accept.load_site` parses the file once and refuses an invalid one with the offending field.
Relative paths under `quality` resolve against the site file's directory.

| field | meaning |
|---|---|
| `name` | path-safe site name; sessions are named `<name>-ab-<a1\|a2\|b1\|b2>` |
| `server.start_argv` | argv that starts one server; must contain `{repo}`; may use `{name}`, `{port}`, `{arm}` (`A` or `B`), and `{arm_args}` |
| `server.arm_args` | optional `{"A": [...], "B": [...]}` list of extra argv tokens (for example per-arm `-e VAR=VAL` switches) expanded where `{arm_args}` appears in `server.start_argv`, so baseline A and candidate B stay cleanly isolated |
| `server.arm_dirs` | optional absolute directory templates, each containing `{arm}`, created before each session starts; mount them as per-arm compile or JIT caches so B never starts on A's warmed cache |
| `server.stop_argv` | optional argv run before start and after the session (for example, remove a named container) |
| `server.coverage_argv` | optional argv run at the end of each session (may use `{repo}`, `{name}`, `{port}`, `{arm}`, `{log}`); prints JSON `{route_hits, fallback_rate}` (or `{fallbacks, total_calls}`) so `max_fallback_rate` and candidate `route_hits` are enforced instead of listed in `gates_not_enforced` |
| `server.port`, `server.health_path`, `server.ready_timeout_s` | readiness: `GET base_url + health_path` until 200, default `/health` and 900 s; a server that exits early fails at once |
| `api.base_url` | base URL template, `{port}` allowed; requests go to `/v1/chat/completions` with streaming |
| `api.served_model` | the request's `model` field |
| `perf.max_tokens` | decode length of every perf request |
| `perf.extra_body` | extra request fields for perf waves, for example a temperature or a switch that ignores end-of-sequence so every request decodes exactly `max_tokens`; may not set `model`, `messages`, `max_tokens`, `stream`, `stream_options` |
| `perf.warmup_waves`, `perf.waves` | unmeasured and measured waves per matrix entry per session (defaults 2 and 3); `waves` is the gate's `repeats` |
| `perf.pool`, `perf.pool_lock` | the perf prompt pool and its lock (see "Perf pool"); relative paths resolve against the site file |
| `matrix` | list of `{id, batch, bucket}`; `bucket` names a pool-lock bucket |
| `memory.argv` | optional; prints one used-MiB number per device per line, sampled once a second during each wave. Absent, or no read succeeded: `peak_memory_gb` is null and `decision.gates_not_enforced` lists `max_peak_memory_gb` |
| `quality.cases`, `quality.lock`, `quality.judge` | case file, lock, judge config |
| `gates` | overrides of `config.DEFAULT_GATES`; unknown names and `repeats` are refused |
| `suites` | `{name: {matrix: [ids] \| "all", quality_per_bucket: int \| "all", quality_concurrency?: int}}`; must define `fast` and `full`; `full` must be `"all"`/`"all"` and may set `quality_concurrency` |
| `deployment` | optional free-form facts recorded in the deployment contract (weights, parallel layout, image) |

`--lint`, and every run before the first server starts, also checks the perf pool (below), that
every suite's `quality_per_bucket` fits every quality bucket, and that the judge's `argv[0]`
exists and is executable on this host.

## Perf pool

Perf waves never send quality cases. `perf.pool` is a JSONL file of `{id, bucket, prompt_tokens,
messages}` rows (other fields are kept and ignored), where `prompt_tokens` counts the
chat-templated prompt the way the server reports `usage.prompt_tokens`; `perf.pool_lock` is

```json
{"pool_sha256": "<sha256 of pool.jsonl bytes>",
 "buckets": {"ctx1k": {"min": 900, "max": 1300}},
 "chat_template_kwargs": {}}
```

Within a session every perf request, warmup included, sends a prompt no other request of that
session sends, because a server with a prefix cache answers a repeated prompt from cache. accept
restarts the server for every session, so A1, B1, B2 and A2 all send the same schedule and A and B
are paired prompt by prompt. Lint refuses a pool whose sha256 differs from the lock, with
duplicate ids or prompts, with a prompt that is also a quality case, with `prompt_tokens` outside
its bucket, or with fewer prompts in a bucket than (warmup_waves + waves) x the sum of the batches
of the session's entries on that bucket.

`perf_pool.plan` takes each bucket's first rows in sha256(id) order and hands them to the entries
on that bucket in matrix order; every session gets that schedule.

Each wave records `prompt_tokens` and `cached_tokens` (from
`usage.prompt_tokens_details.cached_tokens`; null when the server does not report it), plus one
`requests` row per request with its id, token counts, TTFT and TPOT. `compare` sums
the cached tokens beyond `gates.allowed_prefix_tokens` per request (default 0) over both arms of a
case, divides by the case's prompt tokens, and marks the case invalid when the rate exceeds
`max_cache_hit_rate` (default 0.05). The allowance covers the prefix every prompt shares, the chat
template's system message and opening, which a radix cache serves to every request; set it a
little above the longest shared prefix the pool build measured. A wave without per-request rows
counts as one request. `decision.cache_hit_rates` records each case's rate beyond the allowance
and `decision.raw_cache_hit_rates` the plain `cached_tokens / prompt_tokens`.

## Suites

- Perf waves take their prompts from the perf pool, whatever the suite (see "Perf pool").
- The quality probe sends `quality.select_suite(rows, quality_per_bucket)`. Per bucket, each
  category gets a quota proportional to its share of the bucket (largest remainder, ties by
  category name) and takes its cases in sha256(id) order. `"all"` probes every case.
- The probe sends `quality_concurrency` requests at a time when the suite sets it, else the lock's
  `probe.concurrency`. Set 1 for a bs=1 suite so quality is probed on the path that is timed.
  `raw/meta.json` `probe` and the deployment contract record the settings used.
- `raw/meta.json`, `quality.json` and `decision.json` record the suite name, the matrix ids and
  the probed case ids.
- Only `full` is an acceptance verdict. `decision.json` carries `"suite"` and
  `"final": suite == "full"`, and the result `--write-result` writes carries
  `"acceptance": {"suite", "final"}`. Use `fast` to iterate and `full` to decide.

## As a campaign's e2e stage (`--request`)

Point the campaign's e2e stage at accept:

```json
{"agent": {"stage_commands": {"e2e": ["python3", "-m", "e2e_harness.accept",
  "--site", "/abs/site.json", "--suite", "fast", "--request", "{request}"]}}}
```

Rounds run `fast`; the controller copies the result's `acceptance` into the round's decision,
and a winner chosen on a non-final suite is `"final": false` with a `pending` note in
`winner.json` (listed again at the end of `report.md`). Run `full` once on that candidate for the
final verdict. A stage result without `acceptance` measured the request itself and counts as final.

With `--request`, accept measures the request's `matrix`, not a site suite's. Each request case
must have a site matrix entry with the same id and matching batch (`batch == batch_size`, or
`batch == batch_size * dp` when `batch_scope == "per_dp_rank"`), so name the campaign's
`lengths` after the site's buckets (`bs8-short` needs a `short` bucket). A missing case stops the
run before any server starts. Each measurement's `comparison_id` is keyed on the request's case and
`deployment_contract`, so the controller's own `validate_result` accepts the result; the site's
contract is recorded as `decision.json` `accept_contract`. The request supplies the ids, the gates
(perf `waves` stays the repeat count), and defaults for `--baseline-repo` (`baseline_workspace`),
`--candidate-repo` (`workspace`), `--out` (`accept/` beside `request.json`) and `--write-result`
(`output_path`). The suite defaults to `full`; with `--request` it only sets the quality
probe's `quality_per_bucket`, since the matrix is the request's. Skill entries in the request are echoed as the `skill_receipt`, with a
decision note that accept applies the site's quality contract instead of reading them.

## Judge and quality verdict

- Pairs: AA = (A1, A2) per case; AB = (A1, B1) and (A2, B2) per case. The judge sees them blind:
  opaque pair ids, left/right randomized, AA and AB shuffled together.
- Judge = an agent CLI with a pinned model and a pinned prompt file (sha256 recorded). Per pair it
  returns `{"pair_id", "verdict": "same"|"minor"|"different", "reason"}`. `same` and `minor` count as equivalent. Strict JSON; a missing or malformed verdict
  is an error, never a pass.
- Deterministic checks (no LLM): `ANSWER: X` extraction accuracy per arm on `qa_choice`;
  truncation rate (`finish_reason == "length"`) per arm; degenerate outputs (empty, or zlib
  ratio below 0.10).
- The verdict passes iff, with `d = gates.max_quality_drop`:
  `r_ab >= r_aa - d`, `acc_B >= acc_A - p/100`, `trunc_B <= trunc_A + d`,
  `degenerate_B <= degenerate_A`. A arms = A1+A2 pooled, B arms = B1+B2 pooled.
  `p = gates.max_accuracy_drop_pp`, an absolute drop in percentage points calibrated from the
  A/A spread; unset, `p = 100 d`. The verdict records the `p` it used.
- Every row's `quality_passed` = the verdict; it is the only place the verdict enters the
  decision.

## Perf and tail gates (`evidence.compare`)

Per matrix case, A1+A2 samples pool into the baseline and B1+B2 into the candidate.

- Speed: `gates.speed_metric` names the metric, `throughput` (default), `tpot` (`tpot_p99_ms`)
  or `round_ms`. Case ratio = median(candidate) / median(baseline) for throughput, inverted for
  the two latencies, so above 1 is faster. Geomean over cases `>= min_speedup`; every case
  `>= 1 - max_case_regression`; per-arm repeat CV `<= max_cv`. A case whose samples lack the
  metric is rejected (`speed metric X not measured`). `decision.case_speedups` holds the ratios.
- Speculative decoding: when the server's `/metrics` has a counter whose name ends in
  `spec_verify_calls_total`, accept reads it before and after each wave of batch 1, outside the
  timed span. The wave then records `verify_calls`, `accept_len` = (completion tokens - 1) /
  verify calls and `round_ms` = decode time / verify calls, where decode time is TPOT x
  (completion tokens - 1). Waves of more than one request share the counter and record null.
  Use `speed_metric: round_ms` for MTP-on suites: tokens/s and TPOT move with the accept length
  the prompts happened to draw, the round cost moves with the kernels.
  `decision.case_metrics[case] = {round_ms, accept_len}`, each `{baseline, candidate, ratio}` or
  null. `max_accept_len_shift` (default null) rejects a case whose accept-length ratio is outside
  `1 +/- shift`; calibrate the band from an A/A run. Unset, or no case measured, it is listed in
  `gates_not_enforced`.
- Tail latency, per metric (`ttft_p99_ms`, `tpot_p99_ms`): case ratio =
  median(candidate p99) / median(baseline p99).
  - geomean over cases `<= 1 + max_ttft_regression` (or `max_tpot_regression`);
  - every case `<= 1 + max_case_tail_regression` (default 0.15), a guard against one case
    regressing badly while the geomean hides it.
- Absolute caps, checked on every candidate sample: `error_rate <= max_error_rate`,
  `fallback_rate <= max_fallback_rate`, `peak_memory_gb <= max_peak_memory_gb`. A metric that
  was not measured is null. A cap that is unset, or whose metric is null on every candidate
  sample, does not run and appears in `decision.gates_not_enforced` as `{gate: reason}`. accept
  never measures error or fallback rates (a failed request aborts the run; fallbacks need engine
  counters), so those two are always listed.
- `decision.tail = {ttft: {geomean, worst_case, worst_case_id, cases}, tpot: {...}}`.
- Per wave, `ttft_p99_ms` is the p99 over the wave's requests of time to first token, and
  `tpot_p99_ms` the p99 over requests of each request's TPOT: (last chunk time - first chunk
  time) / (completion tokens - 1). `itl_p99_ms`, the p99 over requests of each request's p99
  inter-chunk gap, is recorded and not gated. With a few hundred gaps a request's gap p99 is
  its third-worst gap, and a wave's p99 over 8 requests is their maximum, so one request's
  stalls set it: the first on-GPU A/A read bs8 waves at either 46-51 ms or 78 ms in the same
  arm, a 1.29 case ratio. A stall moves TPOT by only its length over the decode time.

The tail thresholds are data-backed. On recorded runs, with a second baseline session used as a
held-out A/A, the geomean of the case ratios stayed within 0.954-1.037 (ttft) and 0.959-1.024
(tpot), while single A/A case ratios reached 1.138. A geomean gate of a few percent therefore
separates a real regression from noise, and the per-case guard sits above the largest A/A case
ratio.

## Files in a run directory

`raw/meta.json` (order, suite, matrix and probe ids, case and site sha256), `raw/A1.json` ..
`raw/B2.json` (tree, perf samples, probe outputs), `<session>.server.log`, `quality.json` (pairs,
raw judge output, verdicts, verdict), `e2e-result.json`, `decision.json`. A judge that fails
a batch twice stops the run before any verdict and leaves `judge-failure.json` (the error and
every raw attempt of the failed batch). `--judge-only RUN`
recomputes `quality.json` and `decision.json` from `raw/` without a server, for the suite and
probe cases recorded in `raw/meta.json`.
