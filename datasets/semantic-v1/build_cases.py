#!/usr/bin/env python3
"""Build the e2e quality case set (cases.jsonl + cases.lock.json) per docs/QUALITY-SPEC.md.

Needs `transformers` and the served model's tokenizer, CPU only.

  1. Default (GPQA-Diamond 48 short qa_choice cases):
     python3 build_cases.py --tokenizer <dir> --chat-template-kwargs '<json>' \
         --gpqa-jsonl <train.jsonl> --out <dir>

  2. GPQA-Diamond + custom dataset(s) (repeatable --extra-jsonl):
     python3 build_cases.py --tokenizer <dir> --chat-template-kwargs '<json>' \
         --gpqa-jsonl <train.jsonl> --extra-jsonl <custom.jsonl> --out <dir>

  3. Custom dataset(s) only (omit --gpqa-jsonl):
     python3 build_cases.py --tokenizer <dir> --chat-template-kwargs '<json>' \
         --extra-jsonl <custom.jsonl> --out <dir>

  4. Re-select GPQA IDs for a different tokenizer:
     python3 build_cases.py --tokenizer <dir> --gpqa-jsonl <train.jsonl> --select-gpqa

Inputs: gpqa_ids.txt (selected GPQA-Diamond Record IDs), build.json (bucket ranges and default
GPQA count), the external GPQA-Diamond train.jsonl (never committed), and any user-supplied
--extra-jsonl files following docs/QUALITY-SPEC.md. Output bytes depend only on those inputs,
the tokenizer, and chat-template kwargs; built_at in the lock is the only field that changes
between rebuilds.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "harness"))
from e2e_harness import quality  # noqa: E402

GPQA_SOURCE = "modelscope AI-ModelScope/gpqa_diamond (Revision=master, train.jsonl)"

GPQA_INSTRUCTION = """Answer the multiple-choice question above. It comes from a graduate-level exam in {domain} ({subdomain}), written so that a careful expert can find the single correct option while a quick guess usually fails.
How to answer:
1. Restate in one or two sentences what the question is really asking, including any quantities, units, or constraints it gives.
2. Work through the relevant principles or calculations step by step. Keep each step short and check units and orders of magnitude as you go.
3. Compare your result against each of the four options A, B, C and D, and say briefly why the options you reject are wrong.
4. If two options seem close, decide between them using the most specific detail in the question rather than general intuition.
Keep the whole answer under 400 words. Do not repeat the question text and do not add unrelated background. Exactly one option is correct.
The last line of your reply must be exactly `ANSWER: <letter>`, where <letter> is one of A, B, C or D, with nothing after it."""


# ---------------------------------------------------------------- GPQA

def gpqa_seed(record_id: str) -> int:
    return int(hashlib.sha256(record_id.encode()).hexdigest()[:16], 16)


def one_line(s: str) -> str:
    return " ".join(s.split())


def gpqa_case(rec: dict, bucket: str) -> dict:
    rid = rec["Record ID"]
    options = [(rec["Correct Answer"], True)] + [(rec[f"Incorrect Answer {i}"], False) for i in (1, 2, 3)]
    random.Random(gpqa_seed(rid)).shuffle(options)
    letters = "ABCD"
    answer = next(letters[i] for i, (_, ok) in enumerate(options) if ok)
    body = "\n".join(f"{letters[i]}. {one_line(text)}" for i, (text, _) in enumerate(options))
    instruction = GPQA_INSTRUCTION.format(domain=rec["High-level domain"].strip(), subdomain=rec["Subdomain"].strip())
    question = "\n".join(l.strip() for l in rec["Question"].splitlines() if l.strip())
    content = f"{question}\n\n{body}\n\n{instruction}"
    return {
        "id": f"gpqa-{rid.lower()}", "bucket": bucket, "category": "qa_choice", "lang": "en",
        "source": f"GPQA-Diamond (modelscope AI-ModelScope/gpqa_diamond) Record ID {rid}",
        "messages": [{"role": "user", "content": content}],
        "expected": {"type": "choice", "answer": answer},
    }


def load_gpqa(path: Path) -> dict[str, dict]:
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return {r["Record ID"]: r for r in recs}


def load_extra_cases(paths: list[Path]) -> list[dict]:
    """Load user-supplied QUALITY-SPEC JSONL rows (input_tokens will be recomputed)."""
    required = ("id", "bucket", "category", "lang", "source", "messages", "expected")
    cases = []
    for path in paths:
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in required if k not in row]
            if missing:
                raise ValueError(f"{path}:{lineno}: missing required fields {missing}")
            cases.append({k: row[k] for k in required})
    return cases


# ---------------------------------------------------------------- checks

def set_problems(cases: list[dict], lock: dict, target: dict | None = None) -> list[str]:
    """quality.lint_cases on the set as it would be written, plus optional category counts."""
    found = quality.lint_cases(quality.CaseFile(cases, lock["cases_sha256"]), lock)
    if target is not None:
        counts = Counter((c["bucket"], c["category"]) for c in cases)
        if counts != Counter(target):
            found.append(f"counts {dict(counts)} != {target}")
    return found


# ---------------------------------------------------------------- build

def count_tokens(tok, case: dict, chat_kwargs: dict) -> int:
    ids = tok.apply_chat_template(case["messages"], add_generation_prompt=True, tokenize=True, **chat_kwargs)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return len(ids)


def load_build_config(path: Path) -> dict:
    """build.json: bucket token ranges, default GPQA count, probe settings."""
    cfg = json.loads(path.read_text())
    buckets, counts = cfg["buckets"], cfg.get("counts", {})
    if not isinstance(buckets, dict) or not buckets:
        raise SystemExit(f"{path}: buckets must be a non-empty object")
    unknown = set(counts) - set(buckets)
    if unknown:
        raise SystemExit(f"{path}: counts names unknown bucket(s) {sorted(unknown)}")
    gpqa = [b for b, cats in counts.items() if cats.get("qa_choice")]
    if len(gpqa) > 1:
        raise SystemExit(f"{path}: at most one bucket may hold the GPQA qa_choice cases")
    cfg["gpqa_bucket"] = gpqa[0] if gpqa else next(iter(buckets))
    cfg["target"] = {(b, c): n for b, cats in counts.items() for c, n in cats.items() if n}
    return cfg


def build_case_set(
    *,
    cfg: dict,
    gpqa_path: Path | None,
    gpqa_ids_path: Path | None,
    tokenizer_label: str,
    chat_template_kwargs: dict,
    token_counter,
    built_at: str,
    extra_jsonl: list[Path] | None = None,
) -> tuple[list[dict], dict, bytes, list[str]]:
    """Assemble, tokenize, lock, and lint a quality case set."""
    extra_paths = list(extra_jsonl or [])
    if gpqa_path is None and not extra_paths:
        raise ValueError("Provide --gpqa-jsonl and/or at least one --extra-jsonl file")

    buckets, target = cfg["buckets"], cfg.get("target", {})
    gpqa_bucket = cfg["gpqa_bucket"]
    cases: list[dict] = []
    sources: dict[str, object] = {}

    if gpqa_path is not None:
        if gpqa_ids_path is None:
            raise ValueError("--gpqa-ids is required when --gpqa-jsonl is provided")
        gpqa = load_gpqa(gpqa_path)
        ids = gpqa_ids_path.read_text().split()
        cases.extend(gpqa_case(gpqa[rid], gpqa_bucket) for rid in ids)
        sources["gpqa"] = (
            f"{GPQA_SOURCE} sha256 {hashlib.sha256(gpqa_path.read_bytes()).hexdigest()}; "
            f"{len(ids)} Record IDs in {gpqa_ids_path.name}; "
            "options shuffled with seed sha256(Record ID)[:16]"
        )

    if extra_paths:
        cases.extend(load_extra_cases(extra_paths))
        sources["extra_jsonl"] = [
            f"{p.name} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}" for p in extra_paths
        ]

    if not cases:
        raise ValueError("No cases loaded from the provided inputs")

    unknown_buckets = sorted({c["bucket"] for c in cases if c["bucket"] not in buckets})
    if unknown_buckets:
        raise ValueError(
            f"case bucket(s) {unknown_buckets} not defined in config buckets {sorted(buckets)}; "
            f"add them to a copy of build.json and pass --config"
        )

    for c in cases:
        c["input_tokens"] = token_counter(c)
    order = ["id", "bucket", "category", "lang", "source", "messages", "input_tokens", "expected"]
    bucket_rank = {b: i for i, b in enumerate(buckets)}
    cases = sorted(({k: c[k] for k in order} for c in cases), key=lambda c: (bucket_rank[c["bucket"]], c["id"]))

    used_buckets = {c["bucket"] for c in cases}
    active_buckets = {b: rng for b, rng in buckets.items() if b in used_buckets}
    data = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases).encode()
    n = Counter(c["bucket"] for c in cases)

    lock = {
        "cases_sha256": hashlib.sha256(data).hexdigest(),
        "n": {b: n[b] for b in active_buckets},
        "buckets": active_buckets,
        "tokenizer": {"path": tokenizer_label,
                      "how": "tokenizer.apply_chat_template(messages, add_generation_prompt=True, "
                             "tokenize=True, **chat_template_kwargs)"},
        "chat_template_kwargs": chat_template_kwargs,
        "probe": cfg["probe"],
        "sources": sources,
        "built_at": built_at,
    }
    active_target = target if (gpqa_path is not None and not extra_paths and target) else None
    problems = set_problems(cases, lock, active_target)
    return cases, lock, data, problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="directory of the served model's tokenizer")
    ap.add_argument("--chat-template-kwargs", type=json.loads, default={},
                    help="JSON object passed to apply_chat_template, the same kwargs the probe sends")
    ap.add_argument("--gpqa-jsonl", type=Path, default=None,
                    help="GPQA-Diamond train.jsonl (optional if --extra-jsonl is provided)")
    ap.add_argument("--config", type=Path, default=HERE / "build.json")
    ap.add_argument("--gpqa-ids", type=Path, default=HERE / "gpqa_ids.txt")
    ap.add_argument("--extra-jsonl", type=Path, action="append", default=[],
                    help="custom QUALITY-SPEC JSONL file(s) to include (repeatable)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--select-gpqa", action="store_true",
                    help="rewrite --gpqa-ids: records by sha256(Record ID), the first ones inside the "
                         "GPQA bucket's range minus gpqa_select_margin")
    ap.add_argument("--built-at", default=datetime.date.today().isoformat())
    a = ap.parse_args()
    if not isinstance(a.chat_template_kwargs, dict):
        raise SystemExit("--chat-template-kwargs must be a JSON object")
    if a.select_gpqa and a.gpqa_jsonl is None:
        raise SystemExit("--gpqa-jsonl is required with --select-gpqa")
    if not a.select_gpqa and a.gpqa_jsonl is None and not a.extra_jsonl:
        raise SystemExit("Provide --gpqa-jsonl and/or at least one --extra-jsonl file")
    if not a.select_gpqa and a.out is None:
        raise SystemExit("--out is required unless --select-gpqa is set")
    cfg = load_build_config(a.config)
    buckets, target, kwargs = cfg["buckets"], cfg["target"], a.chat_template_kwargs

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    gpqa_bucket = cfg["gpqa_bucket"]

    if a.select_gpqa:
        gpqa = load_gpqa(a.gpqa_jsonl)
        want = target[(gpqa_bucket, "qa_choice")]
        margin = cfg["gpqa_select_margin"]
        lo, hi = buckets[gpqa_bucket]["min"] + margin, buckets[gpqa_bucket]["max"] - margin
        picked = []
        for rid in sorted(gpqa, key=lambda r: hashlib.sha256(r.encode()).hexdigest()):
            if lo <= count_tokens(tok, gpqa_case(gpqa[rid], gpqa_bucket), kwargs) <= hi:
                picked.append(rid)
            if len(picked) == want:
                break
        a.gpqa_ids.write_text("".join(f"{r}\n" for r in picked))
        print(f"selected {len(picked)} of {len(gpqa)} GPQA records into {a.gpqa_ids}")
        return

    try:
        cases, lock, data, problems = build_case_set(
            cfg=cfg,
            gpqa_path=a.gpqa_jsonl,
            gpqa_ids_path=a.gpqa_ids,
            tokenizer_label=a.tokenizer,
            chat_template_kwargs=kwargs,
            token_counter=lambda c: count_tokens(tok, c, kwargs),
            built_at=a.built_at,
            extra_jsonl=a.extra_jsonl,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc))
    if problems:
        for problem in problems:
            print(f"FAIL {problem}", file=sys.stderr)
        sys.exit(1)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "cases.jsonl").write_bytes(data)
    (a.out / "cases.lock.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {len(cases)} cases {lock['n']} sha256 {lock['cases_sha256']} to {a.out}")


if __name__ == "__main__":
    main()
