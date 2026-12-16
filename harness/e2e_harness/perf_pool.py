"""Perf prompt pool: the prompts accept times, kept apart from the quality cases.

A server with a prefix cache answers a repeated prompt from cache, so a wave that resends an
earlier wave's prompt times the cached path. Within a session every request, warmup included,
sends a prompt no other request of that session sends. accept restarts the server for every
session, so no cache survives into the next one, and every session sends the same schedule: A and
B are then paired prompt by prompt, which matters when the prompt text moves the metric (a
speculative draft's accept length does).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .config import read_json, write_json

SESSIONS = ("A1", "B1", "B2", "A2")


@dataclass(frozen=True)
class Pool:
    rows: list
    lock: dict
    sha256: str


def load_pool(path, lock_path):
    data = Path(path).read_bytes()
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    return Pool(rows, read_json(lock_path), hashlib.sha256(data).hexdigest())


def _prompt_key(messages):
    return json.dumps(messages, ensure_ascii=False, sort_keys=True)


def per_session_need(entries, warmup_waves, waves):
    """Prompts one session sends per bucket: every warmup and timed wave of every entry."""
    need = Counter()
    for entry in entries:
        comp = getattr(entry, "composition", None)
        if comp:
            for bucket, count in comp:
                need[bucket] += (warmup_waves + waves) * count
        else:
            need[entry.bucket] += (warmup_waves + waves) * entry.batch
    return need


def lint_pool(pool, entries, warmup_waves, waves, quality_rows):
    """Problems that make the pool unusable for these matrix entries (empty list = usable)."""
    lock = pool.lock
    buckets = lock.get("buckets")
    if not isinstance(buckets, dict) or not buckets or not all(
            isinstance(r, dict) and type(r.get("min")) is int and type(r.get("max")) is int
            for r in buckets.values()):
        return ["pool lock: buckets must map each name to integer min and max"]
    if not isinstance(lock.get("chat_template_kwargs"), dict):
        return ["pool lock: chat_template_kwargs must be an object"]
    problems = []
    if pool.sha256 != lock.get("pool_sha256"):
        problems.append(f"pool sha256 {pool.sha256} != lock {lock.get('pool_sha256')}")
    quality_prompts = {_prompt_key(r.get("messages")) for r in quality_rows}
    for i, row in enumerate(pool.rows):
        label = row.get("id") if isinstance(row.get("id"), str) else f"row {i + 1}"
        messages = row.get("messages")
        if not (isinstance(messages, list) and messages
                and all(isinstance(m, dict) and isinstance(m.get("content"), str) for m in messages)):
            problems.append(f"{label}: messages must be a non-empty list of messages")
        elif _prompt_key(messages) in quality_prompts:
            problems.append(f"{label}: prompt is also a quality case; keep perf and quality apart")
        rng = buckets.get(row.get("bucket"))
        tokens = row.get("prompt_tokens")
        if rng is None:
            problems.append(f"{label}: bucket {row.get('bucket')!r} is not in the pool lock")
        elif type(tokens) is not int or not rng["min"] <= tokens <= rng["max"]:
            problems.append(f"{label}: prompt_tokens {tokens!r} outside bucket {row['bucket']} "
                            f"[{rng['min']}, {rng['max']}]")
    ids = Counter(r.get("id") for r in pool.rows)
    problems.extend(f"{i}: duplicate id" for i, n in ids.items() if n > 1)
    if any(n > 1 for n in Counter(_prompt_key(r.get("messages")) for r in pool.rows).values()):
        problems.append("duplicate prompts in the pool")
    have = Counter(r.get("bucket") for r in pool.rows)
    for bucket, need in sorted(per_session_need(entries, warmup_waves, waves).items()):
        if bucket not in buckets:
            problems.append(f"matrix bucket {bucket} is not in the pool lock")
        elif have[bucket] < need:
            problems.append(
                f"bucket {bucket}: pool has {have[bucket]} prompts, a session needs {need} "
                "(warmup and timed waves x batch, every request of a session a distinct prompt)")
    return problems


def _hash(row):
    return hashlib.sha256(row["id"].encode()).hexdigest()


def plan(pool_rows, entries, warmup_waves, waves):
    """{session: {entry id: [wave, ...]}}, each wave a list of `batch` pool rows, warmups first.

    Every session gets the same schedule. Within it no row appears twice: each bucket's rows are
    taken in sha256(id) order and handed out to the entries on that bucket in matrix order.
    """
    queues = {}
    for bucket, need in per_session_need(entries, warmup_waves, waves).items():
        rows = sorted((r for r in pool_rows if r["bucket"] == bucket), key=_hash)
        if len(rows) < need:
            raise ValueError(f"bucket {bucket}: pool has {len(rows)} prompts, a session needs {need}")
        queues[bucket] = rows[:need]
    schedule = {}
    for entry in entries:
        comp = getattr(entry, "composition", None)
        if comp:
            schedule[entry.id] = [
                [queues[b].pop(0) for b, count in comp for _ in range(count)]
                for _ in range(warmup_waves + waves)
            ]
        else:
            queue = queues[entry.bucket]
            schedule[entry.id] = [[queue.pop(0) for _ in range(entry.batch)]
                                  for _ in range(warmup_waves + waves)]
    return {session: schedule for session in SESSIONS}


DEFAULT_BUCKET_RANGES = {
    "short": {"min": 1024, "max": 2048},
    "mid": {"min": 4096, "max": 8192},
    "long": {"min": 32768, "max": 49152},
}


def _load_corpus_chunks(corpus_path: Path) -> list[str]:
    """Load non-empty text passages from a directory, .txt, or .jsonl file."""
    p = Path(corpus_path)
    chunks = []
    files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
    for fp in files:
        if fp.suffix == ".jsonl":
            for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if isinstance(row, dict):
                    txt = row.get("text") or row.get("content")
                    if not txt and isinstance(row.get("messages"), list) and row["messages"]:
                        txt = row["messages"][0].get("content", "")
                    if isinstance(txt, str) and txt.strip():
                        chunks.append(txt.strip())
        else:
            text = fp.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                chunks.append(text)
    if not chunks:
        raise ValueError(f"no text found in corpus: {corpus_path}")
    return chunks


def _build_token_counter(tokenizer_dir=None, chat_template_kwargs=None):
    """Return a callable `count(messages) -> int` using AutoTokenizer when given, else word count."""
    if tokenizer_dir:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
        kwargs = dict(chat_template_kwargs or {})

        def _count(messages):
            ids = tok.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, **kwargs
            )
            if isinstance(ids, dict) or hasattr(ids, "input_ids"):
                ids = ids["input_ids"]
            return len(ids)

        return _count

    def _approx_count(messages):
        return sum(len(m.get("content", "").split()) for m in messages)

    return _approx_count


def build_pool(
    out_dir,
    *,
    corpus_path,
    bucket_specs,
    tokenizer_dir=None,
    chat_template_kwargs=None,
    exclude_quality_path=None,
    seed=20261023,
):
    """Build a frozen, lint-verified `pool.jsonl` and `pool.lock.json` outside the repo.

    `bucket_specs` maps bucket name -> `{"min": int, "max": int, "count": int}`.
    """
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    chunks = _load_corpus_chunks(Path(corpus_path).expanduser().resolve())
    words = []
    for chunk in chunks:
        words.extend(chunk.split())
    if len(words) < 64:
        raise ValueError(f"corpus too small ({len(words)} words); provide at least 64 words of source text")

    count_tokens = _build_token_counter(tokenizer_dir, chat_template_kwargs)
    rng = random.Random(seed)
    excluded = set()
    if exclude_quality_path and Path(exclude_quality_path).is_file():
        for line in Path(exclude_quality_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                excluded.add(_prompt_key(json.loads(line).get("messages")))

    rows = []
    seen_prompts = set(excluded)
    lock_buckets = {}
    for bname, spec in sorted(bucket_specs.items()):
        lo, hi, need = int(spec["min"]), int(spec["max"]), int(spec["count"])
        if lo < 1 or hi < lo or need < 1:
            raise ValueError(f"invalid bucket spec for {bname!r}: {spec}")
        lock_buckets[bname] = {"min": lo, "max": hi}
        target_words = max(1, (lo + hi) // 2)
        for idx in range(need):
            # Vary start offset + unique task header so every prompt is distinct even on small corpora.
            start = rng.randrange(len(words))
            body_words = []
            w_needed = max(1, target_words - 16)
            pos = start
            while len(body_words) < w_needed:
                take = min(w_needed - len(body_words), len(words) - pos)
                body_words.extend(words[pos : pos + take])
                pos = 0
            header = (
                f"Document excerpt #{idx + 1} (bucket={bname}, sample={seed + idx}): "
                "Read the passage below and provide a concise structured analysis.\n\n"
            )
            content = header + " ".join(body_words)
            messages = [{"role": "user", "content": content}]
            toks = int(count_tokens(messages))
            # Adjust length if real tokenizer count drifts outside [lo, hi].
            for _ in range(8):
                if lo <= toks <= hi:
                    break
                if toks > hi:
                    ratio = max(0.25, ((lo + hi) / 2.0) / toks)
                    body_words = body_words[: max(1, int(len(body_words) * ratio))]
                else:
                    extra = max(1, int(len(body_words) * (((lo + hi) / 2.0) / max(toks, 1) - 1.0)) + 8)
                    for _k in range(extra):
                        body_words.append(words[pos])
                        pos = (pos + 1) % len(words)
                messages = [{"role": "user", "content": header + " ".join(body_words)}]
                toks = int(count_tokens(messages))
            if not (lo <= toks <= hi):
                raise ValueError(
                    f"could not fit prompt {bname}-{idx:05d} into [{lo}, {hi}] tokens (got {toks})"
                )
            key = _prompt_key(messages)
            if key in seen_prompts:
                raise ValueError(f"duplicate prompt generated for {bname}-{idx:05d}; enlarge corpus")
            seen_prompts.add(key)
            rows.append(
                {
                    "id": f"{bname}-{idx:05d}",
                    "bucket": bname,
                    "prompt_tokens": toks,
                    "messages": messages,
                }
            )

    pool_path = out / "pool.jsonl"
    lock_path = out / "pool.lock.json"
    raw = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")
    pool_path.write_bytes(raw)
    lock = {
        "pool_sha256": hashlib.sha256(raw).hexdigest(),
        "buckets": lock_buckets,
        "chat_template_kwargs": dict(chat_template_kwargs or {}),
    }
    write_json(lock_path, lock)
    return pool_path, lock_path, len(rows)


def _parse_bucket_arg(text: str):
    # Format: name=min:max:count (e.g. short=1024:2048:200)
    name, rest = text.split("=", 1)
    lo, hi, cnt = (int(x) for x in rest.split(":"))
    return name.strip(), {"min": lo, "max": hi, "count": cnt}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build a locked perf prompt pool for e2e_harness.accept")
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="generate pool.jsonl and pool.lock.json from a text corpus")
    b.add_argument("--site", help="optional accept-site.json to derive per-bucket prompt counts automatically")
    b.add_argument("--corpus", required=True, help="source text directory, .txt, or .jsonl file")
    b.add_argument("--out-dir", required=True, help="external output directory for pool.jsonl & pool.lock.json")
    b.add_argument(
        "--bucket",
        action="append",
        default=[],
        help="explicit bucket spec name=min:max:count (repeatable; overrides defaults)",
    )
    b.add_argument("--tokenizer", default=None, help="optional HF tokenizer directory for exact token counts")
    b.add_argument("--chat-template-kwargs", default="{}", help="JSON dict passed to apply_chat_template")
    b.add_argument("--exclude-quality", default=None, help="optional quality/cases.jsonl to avoid prompt overlap")
    b.add_argument("--seed", type=int, default=20261023)
    args = ap.parse_args(argv)

    specs = {}
    if args.site:
        from .accept import load_site

        site = load_site(args.site)
        need = per_session_need(site.matrix, site.perf.warmup_waves, site.perf.waves)
        for bname, cnt in need.items():
            rng = DEFAULT_BUCKET_RANGES.get(bname, {"min": 1024, "max": 2048})
            specs[bname] = {"min": rng["min"], "max": rng["max"], "count": cnt}
    for item in args.bucket:
        name, spec = _parse_bucket_arg(item)
        specs[name] = spec
    if not specs:
        raise SystemExit("provide --site accept-site.json and/or at least one --bucket name=min:max:count")

    pool_path, lock_path, total = build_pool(
        args.out_dir,
        corpus_path=args.corpus,
        bucket_specs=specs,
        tokenizer_dir=args.tokenizer,
        chat_template_kwargs=json.loads(args.chat_template_kwargs),
        exclude_quality_path=args.exclude_quality,
        seed=args.seed,
    )
    print(f"Built {total} prompts -> {pool_path} (lock: {lock_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
