---
name: serving-plugin-testing
description: Open-source methodology for end-to-end speed and accuracy acceptance of serving optimizations — paired ABBA sessions against a true native baseline, pure-decode and per-batch metrics, verify/draft breakdown, and the multi-tier accuracy alignment ladder from offline kernels to semantic benchmarks. Chinese copy: SKILL.zh.md.
---

# Serving Plugin Testing: End-to-End Speed and Accuracy Acceptance

> Chinese version: [SKILL.zh.md](SKILL.zh.md)  
> Related skills: `serving-plugin-port` (launch & integration), `kernel-task-tuning` (offline tasks & precision gates).

## When to Use

Use this guide when measuring baseline profiles (`baseline`), verifying integrated round
candidates (`round`), or running final end-to-end A/B and quality acceptance (`e2e`,
`e2e_full`).

### Placeholders Used in This Guide
- `<plugin>`: Out-of-tree serving plugin repository.
- `<PREFIX>`: Plugin environment-variable prefix.
- `<bench_client>`: Load-testing client environment.
- `<eval_client>`: Accuracy evaluation client environment.

---

## 1. Ground Rules for Every Measurement

1. **True native baseline & shared-command dual-arm env isolation**: Disable all plugin
   entry points and unset external model overrides (`ROUTE=stock`) for standalone stock runs.
   When automated A/B harnesses launch both Arm A (baseline snapshot) and Arm B (candidate
   snapshot) with the **same `start_argv`**, never set the master fused switch to `0` (which
   silently turns off Arm B's new kernel as well) and never leave pre-existing tuned roles
   enabled in Arm A (which confounds the baseline). Instead, explicitly set every
   pre-existing role flag to `0` while setting only the candidate-specific flag recognized
   exclusively by Arm B — or use `e2e_harness.accept`'s native `server.arm_args` (`{"A": [...], "B": [...]}`
   expanded at `{arm_args}` in `start_argv`) to pass clean per-arm switches — then verify
   from both arms' server logs that Arm A ran pure stock and Arm B actively dispatched the
   target kernel.
2. **Paired interleaved trials**: Compare baseline (`A`) and candidate (`B`) back-to-back
   under identical flags, build, seed, and GPU lock window using interleaved `ABBA` or `BAAB`
   ordering, running one server at a time on the exact same leased GPUs.
3. **Provenance and hardware health**: Record `git HEAD`, working-tree status, environment
   variables, launch flags, and GPU clocks for every run (a throttled card silently invalidates
   speedup numbers). Verify GPU memory is < 1 GiB before launching and stop servers cleanly
   by port before releasing locks.

---

## 2. Speed Evaluation

### 2.1 Benchmark Suite Design
- **Single-request smoke & parity**: Greedy (`temperature=0`), fixed prompt, short output;
  inspect `accept/round`, `ms/round`, TPOT, and TTFT.
- **Multi-distribution serving matrix**: Cover target batch widths across **>= 5 intra-batch
  KV length distributions** scaled to `max_context_length` (`uniform_short`,
  `uniform_mid_short`, `one_long_rest_short`, `two_long_rest_short`, `mixed_bimodal` /
  `uniform_long`). Use **distinct prompts per request** (repeating one prompt creates
  artificial prefix-cache hits) and disable radix/prefix caching unless explicitly testing
  cache behavior.
- **Sustained / trace-driven load (`steady_pressure`)**: Expose KV cache saturation,
  preemption storms, late-window throughput collapse, and prefix-cache reuse (under DP
  attention, pin multi-turn sessions to consistent DP ranks when measuring prefix reuse).
- **Warm-up before timing**: Send warm-up requests before timed waves to pay one-time JIT
  compilation costs.

### 2.2 Core Metrics
- **Pure decode throughput** (preferred for kernel speedups): Restrict to steady decode steps
  executing inside the target captured graph width band:
  `tok/s = mean_running_bs * accept_len / mean_step_gpu_ms * 1000`.
- **Separate verify and draft timing**: Report `verify_ms`, `draft_ms`, `accept_ms`,
  `state_commit_ms`, and `round_ms` per batch width. Judge operator speedups by **`ms/round`
  or `ms/step` at equal accept length** (accept length naturally fluctuates run-to-run on
  low-precision or MoE models).
- **Fair cross-batch comparison**: When batch compositions differ between runs, compare
  matched-bs pairs or equal-weight per-bs averages rather than raw pooled means.
- **Decode interactivity**: `1000 / TPOT_p90_ms`, where
  `TPOT = (latency - TTFT) / (output_tokens - 1)`. Sanity-check that client `TPOT_p50` stays
  within ~1.5x of server `step_ms / accept_len`; far higher values indicate prefill
  preemption rather than decode kernel latency.
- **Measurement pitfalls**: Never evaluate kernel speed using duplicated prompts, verify
  operator capacity limits do not silently fall back to eager, and never treat greedy-only
  tests as proof against sampling-path bugs.

---

## 3. Multi-Tier Accuracy Alignment Ladder

Walk through these tiers in order from narrowest to broadest scope:

1. **Offline operator / block / layer verification**: Real checkpoint weights against the
   engine's quantized reference across every captured graph width, padded width, and edge
   case, with calibrated tolerances and 100% negative-control failure.
2. **Engine recording replay admission** (native replay vs recorded engine outputs):
   - Post-call caches must be **byte-equal** in every case.
   - **Rule A** (deterministic regime, e.g. short context): exact selection equality and
     bit-equal outputs.
   - **Rule B** (only when an engine top-k kernel exhibits run-to-run index-order
     nondeterminism): top-k inputs are bit-equal, selected index sets are equal with valid
     structure (count, uniqueness, causality, request ownership), and a second replay fed the
     **captured order** produces bit-equal outputs and caches. Record free-order spread as
     the native noise floor.
   - **Never excused**: writes outside valid rows/slots, mutated read-only inputs, or
     corrupted real requests.
   - **Debugging deterministic admission failures**: Keep the recording and stop retrying;
     (a) verify multi-step state chaining first; (b) localize diffs by rank/page/row to
     separate padding semantics, rank ownership, paging tails, and real numerics; (c) compare
     native-vs-native replay to distinguish engine nondeterminism from replay bugs.
3. **Eager route check**: Run with `<PREFIX>_ROUTE_CHECK=1` and graphs disabled to confirm
   every target layer and mode fires and slot/page-table assertions pass.
4. **Draft token agreement via `lm_head`** (for speculative/draft ops): Compare top-1
   predictions of engine vs baseline vs candidate hidden states across extend, accepted, and
   chain steps (far lower variance than end-to-end accept-length A/B).
5. **Engine output parity & fluency**:
   - Stock port (no fused kernels): concurrency-1 greedy outputs must match stock
     **identically**.
   - Low-precision quantized kernels: exact token identity is not expected after tens of
     tokens; verify fluency (no repetition loops, no replacement characters) and proceed to
     semantic/benchmark acceptance.
6. **End-to-end semantic & benchmark evaluation**:
   - Run blind semantic quality probes (`datasets/semantic-v1` via `e2e_harness.accept`)
     calibrated against the A/A noise floor, plus full reasoning/QA benchmarks with generous
     output token budgets (never truncate reasoning outputs).
   - If accuracy drops outside the noise band: repeat both arms first, then bisect operators
     one by one rather than guessing.
