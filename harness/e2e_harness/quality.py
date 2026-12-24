"""Semantic quality probe for request-level A/B acceptance.

A case file holds natural-language prompts with reference context; an agent judge compares the
outputs of two arms for semantic equivalence, blind. The A/A agreement rate is the noise floor the
A/B agreement rate is measured against, because batched decode is not bit-reproducible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .config import read_json
from .evidence import file_hash

PROMPT_TEMPLATE = Path(__file__).with_name("fixtures") / "quality_judge_prompt.md"
ITEMS_MARKER = "{{ITEMS}}"
ARMS = ("A1", "A2", "B1", "B2")
VERDICTS = ("same", "minor", "different")
EQUIVALENT = ("same", "minor")
MIN_PROMPT_RATIO = 0.20
MIN_OUTPUT_RATIO = 0.10
MAX_LINE_REPEATS = 3
PROMPT_HEAD_TAIL = 1500
RESPONSE_HEAD_TAIL = 2000
# Linux caps one argv string at 128 KiB (MAX_ARG_STRLEN); a batch prompt passed as {prompt}
# must stay under it, so batches are closed early by size as well as by count.
ARG_BYTES = 120_000
ID_RE = re.compile(r"[a-z0-9-]+")
ANSWER_RE = re.compile(r"ANSWER:\s*\(?([A-D])\)?")


def _ratio(text):
    raw = text.encode("utf-8")
    return len(zlib.compress(raw)) / len(raw) if raw else 0.0



@dataclass(frozen=True)
class CaseFile:
    rows: list
    sha256: str


def load_cases(path, lock_path):
    data = Path(path).read_bytes()
    rows = []
    for n, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                rows.append({"_error": f"line {n}: invalid JSON ({exc.msg})"})
    lock = read_json(lock_path)
    return CaseFile(rows, hashlib.sha256(data).hexdigest()), lock


def _lint_choice(expected, content):
    problems = []
    if expected.get("answer") not in ("A", "B", "C", "D"):
        problems.append("choice answer must be one of A-D")
    for letter in "ABCD":
        if not re.search(rf"(?m)^{letter}\. ", content):
            problems.append(f"prompt lacks an option line '{letter}. '")
    if "ANSWER:" not in content:
        problems.append("prompt must instruct a final line 'ANSWER: <letter>'")
    return problems


def _lint_key_facts(expected, content):
    facts = expected.get("facts")
    if not isinstance(facts, list) or not 1 <= len(facts) <= 4:
        return ["key_facts needs 1-4 facts"]
    problems = []
    for i, fact in enumerate(facts):
        if not isinstance(fact, dict) or not all(
            isinstance(fact.get(k), str) and fact[k].strip() for k in ("fact", "evidence")
        ):
            problems.append(f"fact {i} needs non-empty fact and evidence strings")
        elif fact["evidence"] not in content:
            problems.append(f"fact {i} evidence is not a verbatim substring of the prompt")
    return problems


def _lint_rubric(expected, content):
    rubric = expected.get("rubric")
    return [] if isinstance(rubric, str) and rubric.strip() else ["rubric must be non-empty"]


@dataclass(frozen=True)
class Category:
    expected_type: str
    lint: object


CATEGORIES = {
    "qa_choice": Category("choice", _lint_choice),
    "passage_qa": Category("key_facts", _lint_key_facts),
    "open_gen": Category("rubric", _lint_rubric),
}


def _lint_lock(lock):
    problems = []
    buckets = lock.get("buckets")
    if not isinstance(buckets, dict) or not buckets:
        return ["lock: buckets missing"]
    for name, rng in buckets.items():
        if not (isinstance(rng, dict) and isinstance(rng.get("min"), int)
                and isinstance(rng.get("max"), int) and 0 < rng["min"] <= rng["max"]):
            problems.append(f"lock: bucket {name} needs integer 0 < min <= max")
    if not isinstance(lock.get("n"), dict) or set(lock["n"]) != set(buckets):
        problems.append("lock: n must give a count for every bucket")
    if not isinstance(lock.get("chat_template_kwargs"), dict):
        problems.append("lock: chat_template_kwargs must be an object")
    probe = lock.get("probe")
    if not (isinstance(probe, dict) and isinstance(probe.get("max_tokens"), int)
            and isinstance(probe.get("concurrency"), int)
            and type(probe.get("temperature")) in (int, float)):
        problems.append("lock: probe needs max_tokens, temperature, concurrency")
    if not isinstance(lock.get("cases_sha256"), str):
        problems.append("lock: cases_sha256 missing")
    return problems


def _lint_row(row, lock):
    if "_error" in row:
        return [row["_error"]]
    problems = []
    if not isinstance(row.get("id"), str) or not ID_RE.fullmatch(row["id"]):
        problems.append("id must match [a-z0-9-]+")
    if row.get("bucket") not in lock["buckets"]:
        problems.append(f"bucket {row.get('bucket')!r} is not in the lock")
    if row.get("lang") not in ("en", "zh"):
        problems.append("lang must be en or zh")
    if not isinstance(row.get("source"), str) or not row["source"].strip():
        problems.append("source must be non-empty")
    messages = row.get("messages")
    content = ""
    if (isinstance(messages, list) and len(messages) == 1 and isinstance(messages[0], dict)
            and messages[0].get("role") == "user" and isinstance(messages[0].get("content"), str)
            and messages[0]["content"].strip()):
        content = messages[0]["content"]
    else:
        problems.append("messages must be exactly one non-empty user message")
    tokens = row.get("input_tokens")
    if not isinstance(tokens, int) or isinstance(tokens, bool):
        problems.append("input_tokens must be an integer")
    elif row.get("bucket") in lock["buckets"]:
        rng = lock["buckets"][row["bucket"]]
        if not rng["min"] <= tokens <= rng["max"]:
            problems.append(
                f"input_tokens {tokens} outside bucket {row['bucket']} [{rng['min']}, {rng['max']}]"
            )
    category = CATEGORIES.get(row.get("category"))
    expected = row.get("expected")
    if category is None:
        problems.append(f"unknown category {row.get('category')!r}")
    elif not isinstance(expected, dict) or expected.get("type") != category.expected_type:
        problems.append(f"{row['category']} requires expected.type {category.expected_type}")
    elif content:
        problems.extend(category.lint(expected, content))
    if content:
        ratio = _ratio(content)
        if ratio < MIN_PROMPT_RATIO:
            problems.append(f"low-information prompt: zlib ratio {ratio:.3f} < {MIN_PROMPT_RATIO}")
        lines = Counter(s.strip() for s in content.splitlines() if s.strip())
        repeated = [s for s, n in lines.items() if n > MAX_LINE_REPEATS]
        if repeated:
            problems.append(
                f"line repeated more than {MAX_LINE_REPEATS} times: {repeated[0][:60]!r}"
            )
    return problems


def lint_cases(cases, lock):
    problems = _lint_lock(lock)
    if problems:
        return problems
    if cases.sha256 != lock["cases_sha256"]:
        problems.append(f"cases sha256 {cases.sha256} != lock {lock['cases_sha256']}")
    for i, row in enumerate(cases.rows):
        label = row.get("id") if isinstance(row.get("id"), str) else f"row {i + 1}"
        problems.extend(f"{label}: {p}" for p in _lint_row(row, lock))
    ids = Counter(r.get("id") for r in cases.rows if isinstance(r.get("id"), str))
    problems.extend(f"{i}: duplicate id" for i, n in ids.items() if n > 1)
    prompts = Counter(
        json.dumps(r.get("messages"), ensure_ascii=False, sort_keys=True) for r in cases.rows
    )
    if any(n > 1 for n in prompts.values()):
        problems.append("duplicate prompts")
    counts = Counter(r.get("bucket") for r in cases.rows)
    for bucket in lock["buckets"]:
        if counts[bucket] != lock["n"][bucket]:
            problems.append(f"bucket {bucket}: {counts[bucket]} cases != lock n {lock['n'][bucket]}")
    return problems


def _hash_order(rows):
    return sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())


def select_suite(cases, per_bucket):
    """The quality probe's cases: `per_bucket` per bucket ("all" keeps every case).

    Each category gets a quota proportional to its share of the bucket (largest remainder, ties
    by category name) and fills it in sha256(id) order, so the subset is a fixed function of the
    case file.
    """
    if per_bucket == "all":
        return list(cases)
    picked = []
    for bucket in sorted({r["bucket"] for r in cases}):
        pool = [r for r in cases if r["bucket"] == bucket]
        if per_bucket > len(pool):
            raise ValueError(f"bucket {bucket} has {len(pool)} cases, suite needs {per_bucket}")
        by_category = {}
        for r in pool:
            by_category.setdefault(r["category"], []).append(r)
        shares = {c: divmod(per_bucket * len(rs), len(pool)) for c, rs in by_category.items()}
        quota = {c: whole for c, (whole, _) in shares.items()}
        short = per_bucket - sum(quota.values())
        for c in sorted(shares, key=lambda c: (-shares[c][1], c))[:short]:
            quota[c] += 1
        for c in sorted(by_category):
            picked.extend(_hash_order(by_category[c])[: quota[c]])
    return picked


def _head_tail(text, keep):
    if len(text) <= 2 * keep:
        return text
    return f"{text[:keep]}\n[... {len(text) - 2 * keep} characters omitted ...]\n{text[-keep:]}"


def _expected_view(expected):
    if expected["type"] == "key_facts":
        return {"type": "key_facts", "facts": [f["fact"] for f in expected["facts"]]}
    return dict(expected)


@dataclass(frozen=True)
class Pair:
    pair_id: str
    kind: str  # AA or AB; never shown to the judge
    case_id: str
    left: str  # arm shown as response_1
    right: str
    view: dict = field(repr=False)


def build_pairs(outputs, cases, seed):
    """outputs: {arm: {case_id: {content, reasoning, finish_reason, prompt_tokens}}}."""
    rng = random.Random(seed)
    pairs = []
    for case in sorted(cases, key=lambda r: r["id"]):
        cid = case["id"]
        for arm in ARMS:
            if cid not in outputs.get(arm, {}):
                raise ValueError(f"no {arm} output for case {cid}")
        for kind, (x, y) in (("AA", ("A1", "A2")), ("AB", ("A1", "B1")), ("AB", ("A2", "B2"))):
            left, right = (x, y) if rng.random() < 0.5 else (y, x)
            pair_id = f"{rng.getrandbits(48):012x}"
            view = {
                "pair_id": pair_id,
                "prompt": _head_tail(case["messages"][0]["content"], PROMPT_HEAD_TAIL),
                "expected": _expected_view(case["expected"]),
                "response_1": _head_tail(outputs[left][cid]["content"], RESPONSE_HEAD_TAIL),
                "response_2": _head_tail(outputs[right][cid]["content"], RESPONSE_HEAD_TAIL),
            }
            pairs.append(Pair(pair_id, kind, cid, left, right, view))
    rng.shuffle(pairs)
    if len({p.pair_id for p in pairs}) != len(pairs):
        raise ValueError("pair id collision; use another seed")
    return pairs



class JudgeError(RuntimeError):
    def __init__(self, message, raw=()):
        super().__init__(message)
        self.raw = list(raw)


@dataclass(frozen=True)
class JudgeConfig:
    argv: tuple
    model: str
    prompt_template: Path = PROMPT_TEMPLATE
    batch_size: int = 8
    parallelism: int = 4
    timeout_s: int = 1200

    def __post_init__(self):
        if not any("{prompt}" in a for a in self.argv):
            raise ValueError("judge argv needs a {prompt} placeholder")
        if not any(self.model in a.replace("{model}", self.model) for a in self.argv):
            raise ValueError(f"judge argv does not pin model {self.model!r}")
        if self.batch_size < 1 or self.parallelism < 1:
            raise ValueError("batch_size and parallelism must be positive")

    @property
    def template(self):
        return Path(self.prompt_template).read_text()

    def record(self):
        return {
            "argv": list(self.argv),
            "model": self.model,
            "prompt_template": str(self.prompt_template),
            "prompt_sha256": file_hash(self.prompt_template),
            "batch_size": self.batch_size,
            "parallelism": self.parallelism,
        }


def load_judge_config(path):
    path = Path(path)
    raw = read_json(path)
    template = raw.get("prompt_template")
    return JudgeConfig(
        argv=tuple(raw["argv"]),
        model=raw["model"],
        prompt_template=(path.parent / template).resolve() if template else PROMPT_TEMPLATE,
        batch_size=raw.get("batch_size", 8),
        parallelism=raw.get("parallelism", 4),
        timeout_s=raw.get("timeout_s", 1200),
    )


def _render(template, views):
    return template.replace(ITEMS_MARKER, json.dumps(views, ensure_ascii=False, indent=1))


def _batches(pairs, cfg):
    template = cfg.template

    def size(batch):
        return len(_render(template, [p.view for p in batch]).encode())

    batches, current = [], []
    for pair in pairs:
        if current and (len(current) == cfg.batch_size or size(current + [pair]) > ARG_BYTES):
            batches.append(current)
            current = []
        if size([pair]) > ARG_BYTES:
            raise JudgeError(f"pair {pair.pair_id} alone exceeds the argv budget")
        current.append(pair)
    return batches + ([current] if current else [])


def _parse(stdout, ids):
    text = stdout.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    items = json.loads(text)
    if not isinstance(items, list):
        raise ValueError("judge output is not a JSON array")
    got = {}
    for item in items:
        if not isinstance(item, dict) or set(item) != {"pair_id", "verdict", "reason"}:
            raise ValueError(f"malformed verdict {item!r}")
        if item["verdict"] not in VERDICTS:
            raise ValueError(f"invalid verdict {item!r}")
        if not isinstance(item["reason"], str) or item["pair_id"] in got:
            raise ValueError(f"bad reason or duplicate pair id {item['pair_id']!r}")
        got[item["pair_id"]] = item
    if set(got) != set(ids):
        raise ValueError(f"verdict ids mismatch: missing {sorted(set(ids) - set(got))}, "
                         f"extra {sorted(set(got) - set(ids))}")
    return got


def _judge_batch(index, batch, cfg, template):
    prompt = _render(template, [p.view for p in batch])
    argv = [a.replace("{model}", cfg.model).replace("{prompt}", prompt) for a in cfg.argv]
    ids = [p.pair_id for p in batch]
    raw, last = [], None
    for attempt in (1, 2):
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=cfg.timeout_s)
            stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired as exc:
            stdout, stderr, rc = exc.stdout or b"", f"timeout after {cfg.timeout_s}s", None
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        raw.append({"batch": index, "attempt": attempt, "pair_ids": ids, "returncode": rc,
                    "stdout": stdout, "stderr": stderr[-4000:]})
        try:
            if rc != 0:
                raise ValueError(f"judge exited {rc}")
            return _parse(raw[-1]["stdout"], ids), raw
        except ValueError as exc:
            last = exc
    raise JudgeError(f"judge batch {index} failed twice: {last}", raw)


def run_judge(pairs, cfg):
    """Return ({pair_id: verdict}, raw judge outputs). Any missing or malformed verdict raises."""
    verdicts, raw = {}, []
    to_judge = []
    for pair in pairs:
        r1 = (pair.view.get("response_1") or "").strip()
        r2 = (pair.view.get("response_2") or "").strip()
        if not r1 and not r2:
            # Identical empty outputs (e.g., both arms truncated inside thinking) are
            # reflexively equivalent; avoid LLM judge flip-flopping on ("", "").
            # Empty vs non-empty still goes to the judge, and aggregate() independently
            # enforces degenerate/truncation drop gates.
            verdicts[pair.pair_id] = {
                "pair_id": pair.pair_id,
                "verdict": "same",
                "reason": "Both responses are empty (identical empty output).",
            }
        else:
            to_judge.append(pair)
    if not to_judge:
        return verdicts, raw
    template = cfg.template
    batches = _batches(to_judge, cfg)
    with ThreadPoolExecutor(cfg.parallelism) as pool:
        results = list(pool.map(lambda ib: _judge_batch(ib[0], ib[1], cfg, template),
                                enumerate(batches)))
    for got, outs in results:
        verdicts.update(got)
        raw.extend(outs)
    return verdicts, raw



def extract_answer(content):
    found = ANSWER_RE.findall(content)
    return found[-1] if found else None


def degenerate(content):
    return not content.strip() or _ratio(content) < MIN_OUTPUT_RATIO


def _rate(flags):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


def _arm_stats(outputs, arms, cases):
    rows = [(outputs[a][c["id"]], c) for a in arms for c in cases]
    return {
        "accuracy": _rate(extract_answer(o["content"]) == c["expected"]["answer"]
                          for o, c in rows if c["category"] == "qa_choice"),
        "truncation": _rate(o["finish_reason"] == "length" for o, _ in rows),
        "degenerate": _rate(degenerate(o["content"]) for o, _ in rows),
    }


def aggregate(pairs, verdicts, outputs, cases, gates):
    """gates: max_quality_drop (fraction) and max_accuracy_drop_pp (points, or None)."""
    d = gates["max_quality_drop"]
    # An absolute floor in percentage points, calibrated from A/A; unset, accuracy shares d.
    accuracy_pp = gates.get("max_accuracy_drop_pp")
    accuracy_pp = d * 100 if accuracy_pp is None else accuracy_pp
    by_kind = {k: [verdicts[p.pair_id]["verdict"] in EQUIVALENT for p in pairs if p.kind == k]
               for k in ("AA", "AB")}
    r_aa, r_ab = _rate(by_kind["AA"]), _rate(by_kind["AB"])
    a = _arm_stats(outputs, ("A1", "A2"), cases)
    b = _arm_stats(outputs, ("B1", "B2"), cases)
    checks = {
        "equivalence": r_ab >= r_aa - d,
        # Compared in rounded points: 0.75 - 0.05 is 0.7000000000000001 in floats.
        "accuracy": a["accuracy"] is None
        or round((a["accuracy"] - b["accuracy"]) * 100, 9) <= accuracy_pp,
        "truncation": b["truncation"] <= a["truncation"] + d,
        # Shares truncation's band: one flaky case landing on B flipped an A/A verdict (F11).
        "degenerate": b["degenerate"] <= a["degenerate"] + d,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "max_quality_drop": d,
        "max_accuracy_drop_pp": accuracy_pp,
        "r_aa": r_aa,
        "r_ab": r_ab,
        "n_aa": len(by_kind["AA"]),
        "n_ab": len(by_kind["AB"]),
        "A": a,
        "B": b,
        "per_arm": {arm: _arm_stats(outputs, (arm,), cases) for arm in ARMS},
        "different_cases": sorted({p.case_id for p in pairs
                                   if verdicts[p.pair_id]["verdict"] not in EQUIVALENT}),
    }



def _selftest_fixture():
    question = (
        "A sealed rigid container holds an ideal gas at 300 K and 100 kPa. The gas is heated until "
        "its temperature reaches 450 K. No gas enters or leaves the container.\n"
        "Which value is the final pressure?\n\n"
        "A. 66.7 kPa\nB. 100 kPa\nC. 150 kPa\nD. 225 kPa\n\n"
        "Think step by step, then end your response with a final line of the form "
        "'ANSWER: <letter>'."
    )
    case = {
        "id": "selftest-gas", "bucket": "short", "category": "qa_choice", "lang": "en",
        "source": "selftest", "messages": [{"role": "user", "content": question}],
        "input_tokens": 0, "expected": {"type": "choice", "answer": "C"},
    }
    base = (
        "At constant volume the pressure of an ideal gas is proportional to its absolute "
        "temperature, so p2 = p1 * T2 / T1 = 100 kPa * 450 / 300 = 150 kPa.\n\nANSWER: C"
    )
    paraphrase = (
        "The container is rigid, so the volume does not change. Gay-Lussac's law gives "
        "p1/T1 = p2/T2. Solving, p2 = 100 kPa x (450 K / 300 K) = 1.5 x 100 kPa = 150 kPa. "
        "The final pressure is therefore 150 kPa.\n\nANSWER: C"
    )
    wrong = (
        "At constant volume the pressure of an ideal gas is proportional to its absolute "
        "temperature, so p2 = p1 * T1 / T2 = 100 kPa * 300 / 450 = 66.7 kPa.\n\nANSWER: A"
    )
    garbage = "At constant volume the pressure " + "the pressure the pressure " * 120
    expect = {"identical": True, "paraphrase": True, "changed-answer": False,
              "repetition": False, "empty": False}
    other = {"identical": base, "paraphrase": paraphrase, "changed-answer": wrong,
             "repetition": garbage, "empty": ""}
    rng = random.Random(0)
    pairs = []
    for name, text in other.items():
        left, right = (base, text) if rng.random() < 0.5 else (text, base)
        view = {"pair_id": name, "prompt": question, "expected": case["expected"],
                "response_1": left, "response_2": right}
        pairs.append(Pair(name, "selftest", case["id"], "x", "y", view))
    return pairs, expect


def judge_selftest(cfg):
    pairs, expect = _selftest_fixture()
    verdicts, _ = run_judge(pairs, cfg)
    failures = []
    for name, equivalent in expect.items():
        v = verdicts[name]
        ok = (v["verdict"] in EQUIVALENT) == equivalent
        print(f"{name:15s} {v['verdict']:9s} {'ok ' if ok else 'BAD'} {v['reason']}")
        if not ok:
            failures.append(name)
    return failures


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m e2e_harness.quality")
    sub = ap.add_subparsers(dest="cmd", required=True)
    lint = sub.add_parser("lint", help="check a case file against its lock")
    lint.add_argument("cases")
    lint.add_argument("--lock", required=True)
    st = sub.add_parser("judge-selftest", help="run the judge on synthetic pairs")
    st.add_argument("--judge-config", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "lint":
        cases, lock = load_cases(args.cases, args.lock)
        problems = lint_cases(cases, lock)
        for p in problems:
            print(p)
        print(f"{len(cases.rows)} cases, {len(problems)} problems")
        return 1 if problems else 0
    failures = judge_selftest(load_judge_config(args.judge_config))
    print("selftest", "FAILED: " + ", ".join(failures) if failures else "passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
