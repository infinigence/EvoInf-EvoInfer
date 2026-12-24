"""Request-level e2e acceptance of a candidate serving tree against a frozen baseline.

Matched interleaved A/B (ABBA or BAAB, server restarted per arm session) on the site's matrix,
then a semantic quality probe in every session. The measurements go through `validate_result`
and `compare`, the same rules a campaign's e2e stage uses. Every site fact (server command,
API, matrix, memory sampler, case files, judge, gates, suites) comes from a site config; see
docs/QUALITY-SPEC.md.

    python -m e2e_harness.accept --site site.json --baseline-repo A --candidate-repo B --out DIR
    python -m e2e_harness.accept --site site.json --judge-only DIR   # redo judge and decision
    python -m e2e_harness.accept --site site.json --lint             # check site and cases
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import perf_pool, quality
from .config import DEFAULT_GATES, digest, normalize_gates, read_json, write_json
from .evidence import compare, file_hash, validate_result
from .startup import require_executable

ORDERS = {
    "ABBA": (("A1", "A", "asc"), ("B1", "B", "asc"), ("B2", "B", "desc"), ("A2", "A", "desc")),
    "BAAB": (("B1", "B", "asc"), ("A1", "A", "asc"), ("A2", "A", "desc"), ("B2", "B", "desc")),
}
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
REQUIRED_SUITES = ("fast", "full")
# The harness owns these request fields; perf.extra_body may not override them.
OWNED_BODY_KEYS = {"model", "messages", "max_tokens", "stream", "stream_options"}
REQUEST_TIMEOUT_S = 900


@dataclass(frozen=True)
class Server:
    start_argv: tuple
    stop_argv: tuple
    port: int
    health_path: str
    ready_timeout_s: float
    arm_dirs: tuple  # directory templates with {arm}, created before each start
    coverage_argv: tuple = ()  # optional JSON probe returning {route_hits, fallback_rate}
    round_probe_argv: tuple = ()  # optional JSON probe returning {round_ms, verify_ms?, draft_ms?, accept_len?}
    pressure_metrics_argv: tuple = ()  # optional JSON probe returning {preemptions?, kv_usage_peak?}
    arm_args: tuple = ()  # optional (("A", (...)), ("B", (...))) expanded where "{arm_args}" appears in start_argv

    def render(self, template, repo, name, arm, log=""):
        def _sub(token):
            return (
                token.replace("{repo}", repo)
                .replace("{name}", name)
                .replace("{port}", str(self.port))
                .replace("{arm}", arm)
                .replace("{log}", str(log))
            )

        extra_map = dict(self.arm_args)
        out = []
        for a in template:
            if a == "{arm_args}":
                out.extend(_sub(tok) for tok in extra_map.get(arm, ()))
            else:
                out.append(_sub(a))
        return out


@dataclass(frozen=True)
class Api:
    base_url: str
    served_model: str


@dataclass(frozen=True)
class Perf:
    max_tokens: int
    extra_body: dict
    warmup_waves: int
    waves: int
    pool: Path
    pool_lock: Path


@dataclass(frozen=True)
class MatrixEntry:
    id: str
    batch: int
    bucket: str | None = None
    composition: tuple = ()
    mode: str = "wave"  # "wave" (synchronized repeats) or "steady_pressure" (sustained continuous load)
    duration_s: float | None = None
    concurrency: int | None = None


@dataclass(frozen=True)
class Suite:
    name: str
    matrix: tuple  # MatrixEntry ids, in site matrix order
    quality_per_bucket: object  # positive int, or "all"
    quality_concurrency: object  # positive int overriding the lock's probe concurrency, or None


@dataclass(frozen=True)
class QualityFiles:
    cases: Path
    lock: Path
    judge: Path


@dataclass(frozen=True)
class Site:
    path: Path
    sha256: str
    name: str
    server: Server
    api: Api
    perf: Perf
    matrix: tuple
    memory_argv: tuple  # empty: peak memory is not measured
    quality: QualityFiles
    gates: dict
    suites: dict
    deployment: dict

    def entries(self, ids):
        return [e for e in self.matrix if e.id in set(ids)]


class SiteError(ValueError):
    pass


def _need(cond, where, message):
    if not cond:
        raise SiteError(f"{where}: {message}")


def _section(raw, key, where, optional=False):
    value = raw.get(key, {} if optional else None)
    _need(isinstance(value, dict), where, f"{key} must be an object")
    return value


def _argv(value, where, allow_empty=False):
    ok = isinstance(value, list) and all(isinstance(a, str) and a for a in value)
    _need(ok and (allow_empty or value), where, "must be a list of non-empty strings")
    return tuple(value)


def _int(value, where, minimum=1):
    _need(type(value) is int and value >= minimum, where, f"must be an integer >= {minimum}")
    return value


def _str(value, where):
    _need(isinstance(value, str) and value.strip(), where, "must be a non-empty string")
    return value


def _per_bucket(value, where):
    if value == "all":
        return value
    return _int(value, where)


def load_site(path):
    """Parse and validate a site config. Relative quality paths resolve against its directory."""
    path = Path(path).resolve()
    data = path.read_bytes()
    try:
        raw = json.loads(data)
    except json.JSONDecodeError as exc:
        raise SiteError(f"{path}: invalid JSON ({exc.msg})") from None
    _need(isinstance(raw, dict), str(path), "site config must be an object")
    name = _str(raw.get("name"), "name")
    _need(NAME_RE.fullmatch(name), "name", "must be path-safe")

    s = _section(raw, "server", "site")
    start = _argv(s.get("start_argv"), "server.start_argv")
    _need(any("{repo}" in a for a in start), "server.start_argv",
          "must mount or select the arm's tree through {repo}")
    stop = _argv(s.get("stop_argv", []), "server.stop_argv", allow_empty=True)
    port = _int(s.get("port"), "server.port")
    _need(port <= 65535, "server.port", "must be <= 65535")
    health = _str(s.get("health_path", "/health"), "server.health_path")
    _need(health.startswith("/"), "server.health_path", "must start with /")
    timeout = s.get("ready_timeout_s", 900)
    _need(type(timeout) in (int, float) and timeout > 0, "server.ready_timeout_s", "must be positive")
    arm_dirs = _argv(s.get("arm_dirs", []), "server.arm_dirs", allow_empty=True)
    _need(all("{arm}" in d and d.startswith("/") for d in arm_dirs), "server.arm_dirs",
          "each must be an absolute path containing {arm}, so the arms never share one")
    coverage_argv = _argv(s.get("coverage_argv", []), "server.coverage_argv", allow_empty=True)
    round_probe_argv = _argv(s.get("round_probe_argv", []), "server.round_probe_argv", allow_empty=True)
    pressure_metrics_argv = _argv(
        s.get("pressure_metrics_argv", []), "server.pressure_metrics_argv", allow_empty=True
    )
    raw_arm_args = s.get("arm_args")
    arm_args = ()
    if raw_arm_args is not None:
        _need(isinstance(raw_arm_args, dict), "server.arm_args", "must be an object mapping 'A'/'B' to argv lists")
        bad_arms = sorted(set(raw_arm_args) - {"A", "B"})
        _need(not bad_arms, "server.arm_args", f"unknown arm keys {bad_arms}; allowed: 'A', 'B'")
        parsed_arm_args = []
        for k in ("A", "B"):
            if k in raw_arm_args:
                parsed_arm_args.append((k, _argv(raw_arm_args[k], f"server.arm_args.{k}", allow_empty=True)))
        arm_args = tuple(parsed_arm_args)
        if any(vals for _, vals in arm_args):
            _need(
                "{arm_args}" in start,
                "server.start_argv",
                "must contain '{arm_args}' when server.arm_args is configured",
            )
    server = Server(
        start, stop, port, health, float(timeout), arm_dirs, coverage_argv,
        round_probe_argv, pressure_metrics_argv, arm_args,
    )

    a = _section(raw, "api", "site")
    api = Api(_str(a.get("base_url"), "api.base_url").replace("{port}", str(port)).rstrip("/"),
              _str(a.get("served_model"), "api.served_model"))

    p = _section(raw, "perf", "site")
    extra = p.get("extra_body", {})
    _need(isinstance(extra, dict), "perf.extra_body", "must be an object")
    _need(not OWNED_BODY_KEYS & set(extra), "perf.extra_body",
          f"may not set {sorted(OWNED_BODY_KEYS & set(extra))}; the harness sends those")
    perf = Perf(_int(p.get("max_tokens"), "perf.max_tokens"), extra,
                _int(p.get("warmup_waves", 2), "perf.warmup_waves", 0),
                _int(p.get("waves", 3), "perf.waves"),
                *((path.parent / _str(p.get(k), f"perf.{k}")).resolve() for k in ("pool", "pool_lock")))

    rows = raw.get("matrix")
    _need(isinstance(rows, list) and rows, "matrix", "must be a non-empty list")
    matrix = []
    for i, m in enumerate(rows):
        where = f"matrix[{i}]"
        _need(isinstance(m, dict), where, "must be an object")
        keys = set(m)
        _need(
            keys <= {"id", "batch", "bucket", "composition", "mode", "duration_s", "concurrency"}
            and {"id", "batch"} <= keys,
            where,
            "needs id, batch, and bucket or composition (optional mode, duration_s, concurrency)",
        )
        _need("bucket" in m or "composition" in m, where, "needs bucket or composition")
        _need(isinstance(m["id"], str) and NAME_RE.fullmatch(m["id"]), where, "id must be path-safe")
        batch = _int(m["batch"], f"{where}.batch")
        bucket = _str(m["bucket"], f"{where}.bucket") if m.get("bucket") is not None else None
        mode = m.get("mode", "wave")
        _need(mode in ("wave", "steady_pressure"), f"{where}.mode", "must be 'wave' or 'steady_pressure'")
        duration_s = m.get("duration_s")
        if mode == "steady_pressure":
            _need(
                not isinstance(duration_s, bool) and isinstance(duration_s, (int, float)) and duration_s > 0,
                f"{where}.duration_s",
                "must be a positive number when mode='steady_pressure'",
            )
            duration_s = float(duration_s)
        elif duration_s is not None:
            _need(
                not isinstance(duration_s, bool) and isinstance(duration_s, (int, float)) and duration_s > 0,
                f"{where}.duration_s",
                "must be a positive number",
            )
            duration_s = float(duration_s)
        concurrency = m.get("concurrency")
        if concurrency is not None:
            concurrency = _int(concurrency, f"{where}.concurrency")
        comp = ()
        if "composition" in m and m["composition"] is not None:
            raw_comp = m["composition"]
            _need(isinstance(raw_comp, dict) and raw_comp, f"{where}.composition",
                  "must be a non-empty bucket->count object")
            pairs = tuple((_str(k, f"{where}.composition"), _int(v, f"{where}.composition.{k}"))
                          for k, v in raw_comp.items())
            _need(sum(v for _, v in pairs) == batch, f"{where}.composition",
                  f"counts sum to {sum(v for _, v in pairs)}, expected batch {batch}")
            comp = pairs
        matrix.append(MatrixEntry(m["id"], batch, bucket, comp, mode, duration_s, concurrency))
    ids = [m.id for m in matrix]
    _need(len(set(ids)) == len(ids), "matrix", "ids must be unique")

    memory = raw.get("memory")
    memory_argv = () if memory is None else _argv(_section(raw, "memory", "site").get("argv"),
                                                  "memory.argv")

    q = _section(raw, "quality", "site")
    files = QualityFiles(*((path.parent / _str(q.get(k), f"quality.{k}")).resolve()
                           for k in ("cases", "lock", "judge")))

    g = _section(raw, "gates", "site", optional=True)
    unknown = set(g) - set(DEFAULT_GATES)
    _need(not unknown, "gates", f"unknown gate(s) {sorted(unknown)}")
    _need("repeats" not in g, "gates.repeats", "is perf.waves; set that instead")
    try:
        gates = normalize_gates({**DEFAULT_GATES, **g, "repeats": perf.waves})
    except ValueError as exc:
        raise SiteError(f"gates: {exc}") from None

    raw_suites = _section(raw, "suites", "site")
    missing = [n for n in REQUIRED_SUITES if n not in raw_suites]
    _need(not missing, "suites", f"must define {', '.join(missing)}")
    suites = {}
    for sname, spec in raw_suites.items():
        where = f"suites.{sname}"
        _need(NAME_RE.fullmatch(sname) and isinstance(spec, dict)
              and {"matrix", "quality_per_bucket"} <= set(spec)
              <= {"matrix", "quality_per_bucket", "quality_concurrency"}, where,
              "needs matrix and quality_per_bucket, optionally quality_concurrency")
        chosen = spec["matrix"]
        if chosen == "all":
            chosen = ids
        _need(isinstance(chosen, list) and chosen and set(chosen) <= set(ids)
              and len(set(chosen)) == len(chosen), f"{where}.matrix",
              "must be \"all\" or a list of distinct matrix ids")
        concurrency = spec.get("quality_concurrency")
        suites[sname] = Suite(sname, tuple(i for i in ids if i in set(chosen)),
                              _per_bucket(spec["quality_per_bucket"], f"{where}.quality_per_bucket"),
                              None if concurrency is None
                              else _int(concurrency, f"{where}.quality_concurrency"))
    full = {k: v for k, v in raw_suites["full"].items() if k != "quality_concurrency"}
    _need(full == {"matrix": "all", "quality_per_bucket": "all"}, "suites.full",
          "must be matrix \"all\" and quality_per_bucket \"all\"; only full is a verdict")

    deployment = _section(raw, "deployment", "site", optional=True)
    return Site(path, hashlib.sha256(data).hexdigest(), name, server, api, perf, tuple(matrix),
                memory_argv, files, gates, suites, deployment)


def lint_site(site, rows, lock):
    """Problems that make a site unusable with this case file (empty list = usable)."""
    problems = []
    pool = Counter(r.get("bucket") for r in rows)
    for suite in site.suites.values():
        if suite.quality_per_bucket == "all":
            continue
        for bucket in sorted(lock["buckets"]):
            if pool[bucket] < suite.quality_per_bucket:
                problems.append(f"suite {suite.name}: bucket {bucket} has {pool[bucket]} cases, "
                                f"quality_per_bucket is {suite.quality_per_bucket}")
    return problems


@dataclass(frozen=True)
class Prepared:
    rows: list
    lock: dict
    judge: quality.JudgeConfig
    pool: perf_pool.Pool


def prepare(site, entries=None):
    """Load and lint the cases, the perf pool and the judge; refuse anything that would fail later.

    `entries` are the matrix entries this run times (default: the whole matrix, as `full` does).
    """
    case_file, lock = quality.load_cases(site.quality.cases, site.quality.lock)
    pool = perf_pool.load_pool(site.perf.pool, site.perf.pool_lock)
    problems = quality.lint_cases(case_file, lock)
    if not problems:
        problems = lint_site(site, case_file.rows, lock) + perf_pool.lint_pool(
            pool, site.matrix if entries is None else entries, site.perf.warmup_waves,
            site.perf.waves, case_file.rows)
    if problems:
        raise SystemExit("refusing to start, lint failed:\n  " + "\n  ".join(problems))
    judge = quality.load_judge_config(site.quality.judge)
    require_executable(judge.argv[0], "judge argv[0]")
    return Prepared(case_file.rows, lock, judge, pool)


# ---------------------------------------------------------------- server sessions


def p99(values):
    if not values:
        return 0.0
    return sorted(values)[max(0, int(math.ceil(0.99 * len(values))) - 1)]


def decode_latency(times, tokens):
    """TPOT is a request's mean time per output token after the first; ITL p99 is its gap tail.

    A wave's tail is a max over few requests, so a gap-tail TPOT flips on one stall in one
    request (A/A bs8 waves read 46-51 ms or 78 ms); the mean moves by stall/tokens.
    """
    gaps = [b - a for a, b in zip(times, times[1:])]
    tpot = (times[-1] - times[0]) / (tokens - 1) if gaps and tokens > 1 else 0.0
    return tpot, p99(gaps)


def wait_healthy(site, proc, log):
    limit = time.time() + site.server.ready_timeout_s
    while time.time() < limit:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode} before it was healthy; see {log}")
        try:
            urllib.request.urlopen(site.api.base_url + site.server.health_path, timeout=3).read()
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"server unhealthy after {site.server.ready_timeout_s:.0f}s; see {log}")


def _extract_spec_fields(obj):
    """Extract per-request speculative decoding telemetry ({verify_calls, accept_len?})
    from a streaming SSE JSON chunk without coupling to any specific serving engine."""
    if not isinstance(obj, dict):
        return None
    vc = obj.get("spec_verify_ct")
    if vc is None:
        vc = obj.get("verify_calls")
    al = obj.get("spec_accept_length")
    if al is None:
        al = obj.get("accept_len")
    if vc is not None and not isinstance(vc, bool) and isinstance(vc, (int, float)) and vc > 0:
        out = {"verify_calls": float(vc)}
        if al is not None and not isinstance(al, bool) and isinstance(al, (int, float)) and al > 0:
            out["accept_len"] = float(al)
        return out
    for k, v in obj.items():
        if k == "choices" and isinstance(v, list):
            for ch in v:
                if isinstance(ch, dict) and isinstance(ch.get("meta_info"), dict):
                    found = _extract_spec_fields(ch["meta_info"])
                    if found:
                        return found
            continue
        if k in ("delta", "message", "content", "reasoning", "reasoning_content"):
            continue
        if isinstance(v, dict):
            found = _extract_spec_fields(v)
            if found:
                return found
        elif isinstance(v, list):
            for el in v:
                if isinstance(el, dict):
                    found = _extract_spec_fields(el)
                    if found:
                        return found
    return None


def stream_chat(site, messages, max_tokens, extra, *, start_barrier=None):
    try:
        body = json.dumps({
            "model": site.api.served_model, "messages": messages, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, **extra,
        }).encode()
        req = urllib.request.Request(
            site.api.base_url + "/v1/chat/completions", data=body,
            headers={"content-type": "application/json", "accept": "text/event-stream"},
        )
    except Exception:
        if start_barrier is not None:
            start_barrier.abort()
        raise
    if start_barrier is not None:
        start_barrier.wait(timeout=30)
    started = time.time()
    ttft = None
    times, all_times, content, reasoning, chunks, empty_frames = [], [], [], [], 0, 0
    usage, finish_reason, req_spec = {}, None, None
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                item = json.loads(payload)
            except Exception:
                continue
            # The usage / extension chunks arrive with an empty choices list.
            usage = item.get("usage") or usage
            found_spec = _extract_spec_fields(item)
            if found_spec:
                req_spec = found_spec
            choices = item.get("choices") or []
            if not choices:
                continue
            finish_reason = choices[0].get("finish_reason") or finish_reason
            delta = choices[0].get("delta") or {}
            text = delta.get("content") or ""
            thinking = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if text or thinking:
                now = time.time()
                if ttft is None:
                    ttft = now - started
                times.append(now)
                all_times.append(now)
                content.append(text)
                reasoning.append(thinking)
                chunks += 1
            elif (
                ttft is not None
                and choices[0].get("finish_reason") is None
                and any(k in delta for k in ("content", "reasoning_content", "reasoning"))
            ):
                # Multi-byte BPE steps can emit valid empty-text SSE frames before the
                # character completes; dropping them stitches two decode steps into a
                # synthetic 2x ITL gap. Record all-frame timestamps separately.
                all_times.append(time.time())
                empty_frames += 1
    elapsed = time.time() - started
    tokens = int(usage.get("completion_tokens") or chunks)
    tpot, itl_p99 = decode_latency(all_times, tokens)
    _, nonempty_itl_p99 = decode_latency(times, tokens)
    return {
        "ttft": ttft or elapsed,
        "elapsed": elapsed,
        "tokens": tokens,
        "prompt_tokens": usage.get("prompt_tokens"),
        # None when the server does not report it: the cache-hit gate is then not enforced.
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "finish_reason": finish_reason,
        "tpot": tpot,
        "itl_p99": itl_p99,
        "nonempty_itl_p99": nonempty_itl_p99,
        "empty_frames": empty_frames,
        "verify_calls": req_spec.get("verify_calls") if req_spec else None,
        "accept_len": req_spec.get("accept_len") if req_spec else None,
    }


class MemorySampler(threading.Thread):
    """Peak over devices of `argv`'s output: one used-MiB number per device per line.

    The peak stays None until one read succeeds, so a sampler that never worked is not a 0 GB pass.
    """

    def __init__(self, argv):
        super().__init__(daemon=True)
        self.argv = list(argv)
        self.peak = None
        self.stop = threading.Event()

    def run(self):
        while self.argv and not self.stop.is_set():
            try:
                out = subprocess.check_output(self.argv, text=True, timeout=10)
                self.peak = max(self.peak or 0.0, max(float(x) for x in out.split()) / 1024.0)
            except Exception:
                pass
            self.stop.wait(1.0)


def fire(site, requests, concurrency):
    n = len(requests)
    if concurrency > 1 and 1 < n <= concurrency:
        barrier = threading.Barrier(n)
        with ThreadPoolExecutor(concurrency) as pool:
            return list(pool.map(lambda r: stream_chat(site, *r, start_barrier=barrier), requests))
    with ThreadPoolExecutor(concurrency) as pool:
        return list(pool.map(lambda r: stream_chat(site, *r), requests))


def perf_requests(site, prompts, pool_lock):
    extra = {**site.perf.extra_body, "chat_template_kwargs": pool_lock["chat_template_kwargs"]}
    return [(row["messages"], site.perf.max_tokens, extra) for row in prompts]


def _total(values):
    return None if any(v is None for v in values) else sum(values)


# Speculative decoding & pressure Prometheus suffixes; match suffixes so no engine is named here.
VERIFY_COUNTER = "spec_verify_calls_total"
PREEMPTION_COUNTER = "num_preemptions_total"
KV_USAGE_GAUGES = ("kv_cache_usage_perc", "gpu_cache_usage_perc")


def _scrape_metrics(site):
    try:
        with urllib.request.urlopen(site.api.base_url + "/metrics", timeout=5) as resp:
            return resp.read().decode("utf-8", "ignore")
    except Exception:
        return None


def _metric_values(text, suffixes):
    if not text:
        return []
    out = []
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name = re.split(r"[{\s]", line, maxsplit=1)[0]
        if any(name.endswith(sfx) for sfx in suffixes):
            try:
                out.append(float(line.rsplit(None, 1)[-1]))
            except ValueError:
                pass
    return out


def read_verify_calls(site):
    """Sum of the verify-round counters on /metrics, or None when the server exposes none."""
    values = _metric_values(_scrape_metrics(site), (VERIFY_COUNTER,))
    return sum(values) if values else None


def read_pressure_metrics(site, repo="", name="", arm="", log=""):
    """Read cumulative preemption count and current KV cache usage fraction (0..1 or 0..100)."""
    if site.server.pressure_metrics_argv:
        argv = site.server.render(site.server.pressure_metrics_argv, repo, name, arm, log=log)
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                raw = json.loads(proc.stdout)
                if isinstance(raw, dict):
                    return {
                        "preemptions": raw.get("preemptions"),
                        "kv_usage_peak": raw.get("kv_usage_peak"),
                    }
            except json.JSONDecodeError:
                pass
    text = _scrape_metrics(site)
    pre = _metric_values(text, (PREEMPTION_COUNTER,))
    kv = _metric_values(text, KV_USAGE_GAUGES)
    kv_max = max(kv) if kv else None
    if kv_max is not None and kv_max > 1.0 and kv_max <= 100.0:
        kv_max = kv_max / 100.0
    return {
        "preemptions": sum(pre) if pre else None,
        "kv_usage_peak": kv_max,
    }


def read_round_probe(site, repo="", name="", arm="", log=""):
    """Query optional server.round_probe_argv for hardware round timing ({round_ms, accept_len?})."""
    if not site.server.round_probe_argv:
        return None
    argv = site.server.render(site.server.round_probe_argv, repo, name, arm, log=log)
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        raw = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict):
        return None
    out = {}
    for k in ("round_ms", "verify_ms", "draft_ms", "accept_len", "verify_calls"):
        v = raw.get(k)
        if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and v >= 0:
            out[k] = float(v)
    return out or None


def spec_stats(results, calls_before, calls_after, probe_override=None, allow_batch=False):
    """Verify rounds, accept length and round cost.

    Precedence:
      1. Authoritative ``server.round_probe_argv`` (``probe_override``).
      2. Per-request speculative decoding telemetry emitted in SSE responses (``verify_calls`` /
         ``spec_verify_ct``), which is exact for any batch size and DP topology.
      3. ``/metrics`` verify counter delta for ``batch == 1`` (or ``allow_batch=True``).
    """
    none = {"verify_calls": None, "accept_len": None, "round_ms": None}
    if probe_override and probe_override.get("round_ms") is not None:
        return {
            "verify_calls": probe_override.get("verify_calls"),
            "accept_len": probe_override.get("accept_len"),
            "round_ms": probe_override["round_ms"],
        }
    if not results:
        return none
    per_req = [
        r for r in results
        if r.get("verify_calls") is not None and r["verify_calls"] > 0 and r.get("tokens", 0) >= 2
    ]
    if per_req:
        round_vals = []
        accept_vals = []
        call_vals = []
        for r in per_req:
            vc = float(r["verify_calls"])
            decode_ms = float(r["tpot"]) * (int(r["tokens"]) - 1) * 1000.0
            round_vals.append(decode_ms / vc)
            al = r.get("accept_len")
            accept_vals.append(float(al) if (al is not None and al > 0) else (int(r["tokens"]) - 1) / vc)
            call_vals.append(vc)
        return {
            "verify_calls": sum(call_vals) / len(call_vals),
            "accept_len": sum(accept_vals) / len(accept_vals),
            "round_ms": statistics.median(round_vals),
        }
    if calls_before is None or calls_after is None:
        return none
    calls = calls_after - calls_before
    if calls <= 0:
        return none
    if len(results) == 1:
        (r,) = results
        if r["tokens"] < 2:
            return none
        decode_ms = r["tpot"] * (r["tokens"] - 1) * 1000.0
        return {
            "verify_calls": calls,
            "accept_len": (r["tokens"] - 1) / calls,
            "round_ms": decode_ms / calls,
        }
    if not allow_batch:
        return none
    valid = [r for r in results if r["tokens"] >= 2]
    if not valid:
        return none
    decode_span_ms = max(r["tpot"] * (r["tokens"] - 1) * 1000.0 for r in valid)
    total_post_first = sum(r["tokens"] - 1 for r in valid)
    return {
        "verify_calls": calls,
        "accept_len": total_post_first / (calls * len(valid)),
        "round_ms": decode_span_ms / calls,
    }


def wave(site, entry, prompts, pool_lock, repo="", name="", arm="", log=""):
    requests = perf_requests(site, prompts, pool_lock)
    sampler = MemorySampler(site.memory_argv)
    sampler.start()
    calls_before = read_verify_calls(site) if entry.batch == 1 else None
    pre_before = read_pressure_metrics(site, repo, name, arm, log) if site.server.pressure_metrics_argv else {}
    try:
        t0 = time.time()
        results = fire(site, requests, entry.batch)
        wall = time.time() - t0
    finally:
        sampler.stop.set()
        sampler.join(timeout=15)
    calls_after = read_verify_calls(site) if calls_before is not None else None
    pre_after = read_pressure_metrics(site, repo, name, arm, log) if site.server.pressure_metrics_argv else {}
    probe_override = read_round_probe(site, repo, name, arm, log)
    spec = spec_stats(results, calls_before, calls_after, probe_override=probe_override, allow_batch=False)
    preemptions = None
    if pre_before.get("preemptions") is not None and pre_after.get("preemptions") is not None:
        preemptions = max(0.0, float(pre_after["preemptions"]) - float(pre_before["preemptions"]))
    kv_peak = max(
        [v for v in (pre_before.get("kv_usage_peak"), pre_after.get("kv_usage_peak")) if v is not None],
        default=None,
    )
    total_tokens = sum(r["tokens"] for r in results)
    return {
        "output_tokens": total_tokens,
        "elapsed_s": wall,
        "throughput": total_tokens / wall if wall else 0.0,
        "ttft_p99_ms": p99([r["ttft"] for r in results]) * 1000.0,
        "tpot_p99_ms": p99([r["tpot"] for r in results]) * 1000.0,
        "itl_p99_ms": p99([r["itl_p99"] for r in results]) * 1000.0,
        "nonempty_itl_p99_ms": p99([r["nonempty_itl_p99"] for r in results]) * 1000.0,
        "empty_frames": sum(r.get("empty_frames", 0) for r in results),
        "prompt_tokens": _total([r["prompt_tokens"] for r in results]),
        "cached_tokens": _total([r["cached_tokens"] for r in results]),
        "requests": [
            {
                "id": row["id"],
                "prompt_tokens": r["prompt_tokens"],
                "cached_tokens": r["cached_tokens"],
                "output_tokens": r["tokens"],
                "ttft_ms": r["ttft"] * 1000.0,
                "tpot_ms": r["tpot"] * 1000.0,
                "verify_calls": r["verify_calls"] if r.get("verify_calls") is not None else spec["verify_calls"],
                "accept_len": (
                    r["accept_len"]
                    if r.get("accept_len") is not None
                    else (
                        (r["tokens"] - 1) / r["verify_calls"]
                        if r.get("verify_calls") and r["tokens"] >= 2
                        else spec["accept_len"]
                    )
                ),
                "round_ms": (
                    r["tpot"] * (r["tokens"] - 1) * 1000.0 / r["verify_calls"]
                    if r.get("verify_calls") and r["tokens"] >= 2
                    else spec["round_ms"]
                ),
            }
            for row, r in zip(prompts, results)
        ],
        "accept_len": spec["accept_len"],
        "round_ms": spec["round_ms"],
        "preemptions": preemptions,
        "kv_usage_peak": kv_peak,
        "throughput_decay_ratio": None,
        "peak_memory_gb": sampler.peak,
        # A failed request aborts the run, and fallbacks need engine counters: neither is measured.
        "error_rate": None,
        "fallback_rate": None,
        "route_hits": None,
    }


def steady_pressure_run(site, entry, prompts, pool_lock, repo="", name="", arm="", log=""):
    """Sustained continuous concurrent load over `entry.duration_s` to expose KV saturation,
    preemptions, and late-window throughput collapse invisible to short synchronized waves."""
    concurrency = entry.concurrency or entry.batch
    duration_s = float(entry.duration_s or 30.0)
    reqs = perf_requests(site, prompts, pool_lock)
    if not reqs:
        raise RuntimeError(f"steady_pressure case {entry.id} has no prompts")
    sampler = MemorySampler(site.memory_argv)
    sampler.start()
    calls_before = read_verify_calls(site)
    pre_before = read_pressure_metrics(site, repo, name, arm, log)
    kv_samples = [v for v in (pre_before.get("kv_usage_peak"),) if v is not None]
    completed = []  # (finish_offset_s, row, result)
    lock_obj = threading.Lock()
    next_idx = [0]
    t0 = time.time()
    deadline = t0 + duration_s

    def _worker():
        while time.time() < deadline:
            with lock_obj:
                idx = next_idx[0]
                next_idx[0] += 1
            row = prompts[idx % len(prompts)]
            spec_req = reqs[idx % len(reqs)]
            res = stream_chat(site, *spec_req)
            done_at = time.time() - t0
            with lock_obj:
                completed.append((done_at, row, res))

    try:
        with ThreadPoolExecutor(concurrency) as pool:
            futs = [pool.submit(_worker) for _ in range(concurrency)]
            while any(not f.done() for f in futs):
                pm = read_pressure_metrics(site, repo, name, arm, log)
                if pm.get("kv_usage_peak") is not None:
                    kv_samples.append(float(pm["kv_usage_peak"]))
                time.sleep(min(1.0, max(0.05, duration_s / 10.0)))
            for f in futs:
                f.result()
        wall = time.time() - t0
    finally:
        sampler.stop.set()
        sampler.join(timeout=15)

    calls_after = read_verify_calls(site) if calls_before is not None else None
    pre_after = read_pressure_metrics(site, repo, name, arm, log)
    if pre_after.get("kv_usage_peak") is not None:
        kv_samples.append(float(pre_after["kv_usage_peak"]))
    probe_override = read_round_probe(site, repo, name, arm, log)
    results = [r for _, _, r in completed]
    spec = spec_stats(results, calls_before, calls_after, probe_override=probe_override, allow_batch=True)
    total_tokens = sum(r["tokens"] for r in results)

    # Split completed requests into early vs. late halves to quantify late-window collapse.
    midpoint = wall / 2.0
    early_tokens = sum(r["tokens"] for dt, _, r in completed if dt <= midpoint)
    late_tokens = sum(r["tokens"] for dt, _, r in completed if dt > midpoint)
    decay_ratio = None
    if early_tokens > 0 and midpoint > 0:
        decay_ratio = (late_tokens / midpoint) / (early_tokens / midpoint)

    preemptions = None
    if pre_before.get("preemptions") is not None and pre_after.get("preemptions") is not None:
        preemptions = max(0.0, float(pre_after["preemptions"]) - float(pre_before["preemptions"]))

    return {
        "mode": "steady_pressure",
        "completed_requests": len(results),
        "output_tokens": total_tokens,
        "elapsed_s": wall,
        "throughput": total_tokens / wall if wall else 0.0,
        "ttft_p99_ms": p99([r["ttft"] for r in results]) * 1000.0,
        "tpot_p99_ms": p99([r["tpot"] for r in results]) * 1000.0,
        "itl_p99_ms": p99([r["itl_p99"] for r in results]) * 1000.0,
        "nonempty_itl_p99_ms": p99([r["nonempty_itl_p99"] for r in results]) * 1000.0,
        "empty_frames": sum(r.get("empty_frames", 0) for r in results),
        "prompt_tokens": _total([r["prompt_tokens"] for r in results]),
        "cached_tokens": _total([r["cached_tokens"] for r in results]),
        "requests": [
            {"id": row["id"], "prompt_tokens": r["prompt_tokens"],
             "cached_tokens": r["cached_tokens"], "output_tokens": r["tokens"],
             "ttft_ms": r["ttft"] * 1000.0, "tpot_ms": r["tpot"] * 1000.0}
            for _, row, r in completed
        ],
        "accept_len": spec["accept_len"],
        "round_ms": spec["round_ms"],
        "preemptions": preemptions,
        "kv_usage_peak": max(kv_samples) if kv_samples else None,
        "throughput_decay_ratio": decay_ratio,
        "peak_memory_gb": sampler.peak,
        "error_rate": None,
        "fallback_rate": None,
        "route_hits": None,
    }


def probe_settings(lock, suite):
    """The lock's probe settings with the suite's concurrency, if it sets one."""
    if suite.quality_concurrency is None:
        return lock["probe"]
    return {**lock["probe"], "concurrency": suite.quality_concurrency}


def probe(site, probe_rows, lock):
    settings = lock["probe"]
    extra = {"temperature": settings["temperature"],
             "chat_template_kwargs": lock["chat_template_kwargs"]}
    got = fire(site, [(r["messages"], settings["max_tokens"], extra) for r in probe_rows],
               settings["concurrency"])
    return {row["id"]: {k: g[k] for k in ("content", "reasoning", "finish_reason", "prompt_tokens")}
            for row, g in zip(probe_rows, got)}


def read_coverage(site, repo, name, arm, log):
    """Query optional server.coverage_argv for route hits and fallback rate.

    The probe writes JSON with optional `route_hits` (int or {route: int}), `fallback_rate`
    (float in [0, 1], or derived from `fallbacks` / `total_calls`), and optional `details`.
    """
    if not site.server.coverage_argv:
        return None
    argv = site.server.render(site.server.coverage_argv, repo, name, arm, log=log)
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(
            f"coverage_argv failed ({proc.returncode}) for {name}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    try:
        raw = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"coverage_argv returned invalid JSON for {name}: {exc}") from None
    if not isinstance(raw, dict):
        raise RuntimeError(f"coverage_argv must return a JSON object for {name}")
    route_hits = raw.get("route_hits")
    if route_hits is not None:
        if isinstance(route_hits, dict):
            if not all(
                isinstance(k, str) and not isinstance(v, bool) and isinstance(v, (int, float)) and v >= 0
                for k, v in route_hits.items()
            ):
                raise RuntimeError(f"coverage_argv route_hits dict has invalid entries for {name}")
        elif isinstance(route_hits, bool) or not isinstance(route_hits, (int, float)) or route_hits < 0:
            raise RuntimeError(f"coverage_argv route_hits must be non-negative int/dict for {name}")
    fallback_rate = raw.get("fallback_rate")
    if fallback_rate is None and raw.get("fallbacks") is not None and raw.get("total_calls") is not None:
        fb, total = raw["fallbacks"], raw["total_calls"]
        if (
            not isinstance(fb, bool)
            and not isinstance(total, bool)
            and isinstance(fb, (int, float))
            and isinstance(total, (int, float))
            and fb >= 0
            and total > 0
        ):
            fallback_rate = float(fb) / float(total)
    if fallback_rate is not None:
        if isinstance(fallback_rate, bool) or not isinstance(fallback_rate, (int, float)) or not (0.0 <= fallback_rate <= 1.0):
            raise RuntimeError(f"coverage_argv fallback_rate must be in [0, 1] for {name}: {fallback_rate!r}")
        fallback_rate = float(fallback_rate)
    return {
        "route_hits": route_hits,
        "fallback_rate": fallback_rate,
        "details": raw.get("details"),
        "raw": raw,
    }


def run_session(site, repo, arm, name, entries, prompts, probe_rows, lock, pool_lock, outdir):
    """prompts: {entry id: [wave rows, ...]} for this session, warmup waves first."""
    log = outdir / f"{name}.server.log"
    stop = site.server.render(site.server.stop_argv, repo, name, arm, log=log)
    if stop:
        subprocess.run(stop, capture_output=True)
    for d in site.server.render(site.server.arm_dirs, repo, name, arm, log=log):
        Path(d).mkdir(parents=True, exist_ok=True)
    samples = {}
    coverage = None
    with log.open("w") as handle:
        proc = subprocess.Popen(site.server.render(site.server.start_argv, repo, name, arm, log=log),
                                stdout=handle, stderr=subprocess.STDOUT)
        try:
            wait_healthy(site, proc, log)
            for entry in entries:
                planned = prompts[entry.id]
                for rows in planned[:site.perf.warmup_waves]:
                    fire(site, perf_requests(site, rows, pool_lock), entry.batch)
                if entry.mode == "steady_pressure":
                    got = [
                        steady_pressure_run(site, entry, rows, pool_lock, repo=repo, name=name, arm=arm, log=log)
                        for rows in planned[site.perf.warmup_waves:]
                    ]
                else:
                    got = [
                        wave(site, entry, rows, pool_lock, repo=repo, name=name, arm=arm, log=log)
                        for rows in planned[site.perf.warmup_waves:]
                    ]
                samples[entry.id] = got
                print(f"{name} {entry.id} tps {[round(s['throughput'], 1) for s in got]}", flush=True)
            outputs = probe(site, probe_rows, lock)
            print(f"{name} quality probe: {len(outputs)} cases", flush=True)
            handle.flush()
            coverage = read_coverage(site, repo, name, arm, log)
            if coverage is not None:
                for waves in samples.values():
                    for sample in waves:
                        sample["route_hits"] = coverage["route_hits"]
                        sample["fallback_rate"] = coverage["fallback_rate"]
                print(
                    f"{name} coverage: route_hits={coverage['route_hits']} fallback_rate={coverage['fallback_rate']}",
                    flush=True,
                )
        finally:
            proc.terminate()
            if stop:
                subprocess.run(stop, capture_output=True)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
    return samples, outputs, coverage


# ---------------------------------------------------------------- verdict


def write_artifact(path, value):
    write_json(path, value)
    return {"path": str(path), "sha256": file_hash(path)}


def deployment_contract(site, suite, prepared):
    lock, judge = prepared.lock, prepared.judge
    return {
        "immutable": {
            **site.deployment,
            "served_model": site.api.served_model,
            "perf": {"max_tokens": site.perf.max_tokens, "extra_body": site.perf.extra_body,
                     "pool_sha256": prepared.pool.sha256},
        },
        "quality": {
            "metric": "agent-judged semantic equivalence, A/B held to the A1/A2 floor",
            "suite": suite.name,
            "cases_sha256": lock["cases_sha256"],
            "chat_template_kwargs": lock["chat_template_kwargs"],
            "probe": probe_settings(lock, suite),
            "judge_model": judge.model,
            "judge_prompt_sha256": judge.record()["prompt_sha256"],
            "max_quality_drop": site.gates["max_quality_drop"],
            "max_accuracy_drop_pp": site.gates["max_accuracy_drop_pp"],
        },
    }


def adopt_request(site, harness_request):
    """Gates and ids from an attempt's request.json; perf.waves stays the repeat count."""
    gates = dict(site.gates)
    if harness_request:
        gates.update({k: v for k, v in (harness_request.get("config", {}).get("gates") or {}).items()
                      if k in gates})
        gates["repeats"] = site.perf.waves
        normalize_gates(gates)
        print("adopted gates from request:", gates)
    return gates


def request_entries(site, harness_request):
    """A campaign attempt measures its own matrix; each case must be a site entry of equal batch.

    When `batch_scope == "per_dp_rank"`, the site matrix may specify either the per-rank
    `batch_size` or the global client concurrency `batch_size * dp`.
    """
    by_id = {e.id: e for e in site.matrix}
    entries = []
    for case in harness_request["matrix"]:
        entry = by_id.get(case["id"])
        bs = case.get("batch_size")
        dp = int((case.get("parallel") or {}).get("dp", 1)) if case.get("batch_scope") == "per_dp_rank" else 1
        allowed = {bs, bs * dp} if isinstance(bs, int) else {bs}
        if entry is None or entry.batch not in allowed:
            raise SystemExit(
                f"request case {case['id']} (batch {bs}, allowed {sorted(x for x in allowed if x is not None)}) "
                f"has no site matrix entry with that id and batch; name the campaign's lengths after the site's buckets")
        entries.append(entry)
    return entries


def judge_and_decide(site, suite, out, meta, gathered, prepared, gates, harness_request,
                     write_result, seed):
    lock, judge = prepared.lock, prepared.judge
    probed = set(meta["quality_cases"])
    case_rows = [r for r in prepared.rows if r["id"] in probed]
    outputs = {label: gathered[label]["outputs"] for label in quality.ARMS}
    pairs = quality.build_pairs(outputs, case_rows, seed)
    failure = out / "judge-failure.json"
    try:
        verdicts, raw_judge = quality.run_judge(pairs, judge)
    except quality.JudgeError as exc:
        write_json(failure, {"error": str(exc), "judge": judge.record(), "seed": seed,
                             "raw_judge": exc.raw})
        raise SystemExit(f"{exc}; raw judge output in {failure}") from None
    failure.unlink(missing_ok=True)
    verdict = quality.aggregate(pairs, verdicts, outputs, case_rows, gates)
    quality_artifact = write_artifact(out / "quality.json", {
        "suite": suite.name,
        "matrix_cases": meta["matrix_cases"],
        "quality_cases": meta["quality_cases"],
        "cases_sha256": lock["cases_sha256"],
        "judge": judge.record(),
        "seed": seed,
        "pairs": [{"pair_id": p.pair_id, "kind": p.kind, "case_id": p.case_id,
                   "left": p.left, "right": p.right, "view": p.view} for p in pairs],
        "raw_judge": raw_judge,
        "verdicts": verdicts,
        "verdict": verdict,
    })
    print("quality verdict:", json.dumps({k: verdict[k] for k in ("passed", "checks", "r_aa", "r_ab")}))

    if harness_request:
        # The controller re-validates against its own request: its matrix and contract key the ids.
        matrix = [c for c in harness_request["matrix"] if c["id"] in set(meta["matrix_cases"])]
        contract = harness_request["deployment_contract"]
    else:
        matrix = [{"id": e.id, "batch": e.batch, "bucket": e.bucket,
                   "output_tokens": site.perf.max_tokens, "extra_body": site.perf.extra_body}
                  for e in site.entries(meta["matrix_cases"])]
        contract = deployment_contract(site, suite, prepared)
    measurements = []
    for case in matrix:
        cid = case["id"]
        measurements.append({
            "case_id": cid,
            "comparison_id": digest({"case": case, "deployment": contract}),
            "quality_passed": verdict["passed"],
            "order": meta["order"],
            "baseline_samples": [s for label in ("A1", "A2") for s in gathered[label]["samples"][cid]],
            "candidate_samples": [s for label in ("B1", "B2") for s in gathered[label]["samples"][cid]],
        })
    hr = harness_request or {}
    request = {
        "run_id": hr.get("run_id", f"{site.name}-e2e-accept"),
        "job_id": hr.get("job_id", f"{site.name}.e2e"),
        "attempt_id": hr.get("attempt_id", "attempt-1"),
        "config_id": hr.get("config_id", f"accept-{suite.name}"),
        "stage": "e2e",
        "simulate": False,
        "matrix": matrix,
        "deployment_contract": contract,
        "config": {"gates": gates},
        "skills": hr.get("skills", {}),
        "comparison_ids": {m["case_id"]: m["comparison_id"] for m in measurements},
    }
    skill_entries = request["skills"].get("entries", [])
    notes = []
    if skill_entries:
        notes.append(
            "request skills " + ", ".join(sorted(e["id"] for e in skill_entries)) + " are echoed as "
            "the receipt; accept applies the site's quality contract and does not read them")
    result = {
        "run_id": request["run_id"], "job_id": request["job_id"],
        "attempt_id": request["attempt_id"], "config_id": request["config_id"],
        "status": "ok", "simulated": False,
        "artifacts": [quality_artifact] + [
            {"path": str(p), "sha256": file_hash(p)} for p in sorted((out / "raw").glob("*.json"))
        ],
        "measurements": measurements,
        "acceptance": {"suite": suite.name, "final": suite.name == "full"},
        "agent_models": {"judge": judge.model},
        "notes": notes,
    }
    if skill_entries:
        result["skill_receipt"] = {e["id"]: e["sha256"] for e in skill_entries}
    validate_result(result, request, out)
    decision = compare(result, gates)
    decision["suite"] = suite.name
    decision["final"] = suite.name == "full"
    decision["matrix_cases"] = meta["matrix_cases"]
    decision["quality_cases"] = meta["quality_cases"]
    decision["gates"] = gates
    decision["quality"] = {k: verdict[k] for k in
                           ("passed", "checks", "r_aa", "r_ab", "n_aa", "n_ab", "A", "B")}
    decision["notes"] = notes
    if harness_request:
        decision["accept_contract"] = deployment_contract(site, suite, prepared)
    decision["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    result_artifact = write_artifact(out / "e2e-result.json", result)
    decision_artifact = write_artifact(out / "decision.json", decision)
    if write_result:
        harness_result = dict(
            result,
            decision=decision,
            artifacts=[result_artifact, decision_artifact, quality_artifact],
        )
        write_json(write_result, harness_result)
        print(f"wrote harness result.json to {write_result}")
    print(json.dumps({k: decision[k] for k in ("accepted", "suite", "final", "speedup", "reasons", "tail",
                                                      "gates_not_enforced")},
                     ensure_ascii=False, indent=1))
    return 0 if decision["accepted"] else 2


def suite_counts(rows, suite):
    picked = quality.select_suite(rows, suite.quality_per_bucket)
    return {f"{b}/{c}": n for (b, c), n in sorted(Counter((r["bucket"], r["category"]) for r in picked).items())}


def lint(site):
    prepared = prepare(site)
    print(f"{site.path}: {len(prepared.rows)} cases, lint clean")
    for suite in site.suites.values():
        counts = suite_counts(prepared.rows, suite)
        print(f"suite {suite.name}: matrix {list(suite.matrix)}; "
              f"quality_per_bucket {suite.quality_per_bucket}; {sum(counts.values())} probe cases {counts}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m e2e_harness.accept")
    ap.add_argument("--site", required=True, help="site config (see docs/QUALITY-SPEC.md)")
    ap.add_argument("--baseline-repo", help="frozen baseline source tree (A arm)")
    ap.add_argument("--candidate-repo", help="candidate source tree (B arm)")
    ap.add_argument("--out", help="run directory")
    ap.add_argument("--suite", help="suite name from the site (default full; only full is final)")
    ap.add_argument("--order", choices=sorted(ORDERS), default="ABBA")
    ap.add_argument("--request", default="",
                    help="attempt request.json: measure its matrix, adopt its ids and gates, and default "
                         "the repos, --out and --write-result from it (see docs/QUALITY-SPEC.md)")
    ap.add_argument("--write-result", default="", help="where to write the harness result.json")
    ap.add_argument("--seed", type=int, default=0, help="judge pair blinding seed")
    ap.add_argument("--judge-only", default="", metavar="RUN_DIR",
                    help="redo judge, verdict and decision from RUN_DIR/raw without a server")
    ap.add_argument("--lint", action="store_true",
                    help="lint site and cases, print each suite's probe counts, start nothing")
    ap.add_argument("--clean-arm-cache", action="store_true",
                    help="clear site.server.arm_dirs before starting sessions to eliminate cache asymmetry")
    args = ap.parse_args(argv)

    site = load_site(args.site)
    if args.lint:
        return lint(site)
    harness_request = read_json(args.request) if args.request else None
    if harness_request:
        args.baseline_repo = args.baseline_repo or harness_request["baseline_workspace"]
        args.candidate_repo = args.candidate_repo or harness_request["workspace"]
        args.out = args.out or str(Path(harness_request["request_path"]).parent / "accept")
        args.write_result = args.write_result or harness_request["output_path"]
    meta = None
    if args.judge_only:
        out = Path(args.judge_only).resolve()
        meta = read_json(out / "raw" / "meta.json")
        suite_name = meta["suite"]
        if args.suite and args.suite != suite_name:
            raise SystemExit(f"run used suite {suite_name}, --suite says {args.suite}")
    else:
        missing = [f"--{k.replace('_', '-')}" for k in ("baseline_repo", "candidate_repo", "out")
                   if not getattr(args, k)]
        if missing:
            ap.error(f"{', '.join(missing)} required unless --judge-only or --lint")
        suite_name = args.suite or "full"
    if suite_name not in site.suites:
        raise SystemExit(f"no suite {suite_name!r} in {site.path}; have {sorted(site.suites)}")
    suite = site.suites[suite_name]
    entries = request_entries(site, harness_request) if harness_request else site.entries(suite.matrix)
    prepared = prepare(site, entries)
    gates = adopt_request(site, harness_request)

    if meta is not None:
        if meta["cases_sha256"] != prepared.lock["cases_sha256"]:
            raise SystemExit(f"run used cases {meta['cases_sha256']}, lock is {prepared.lock['cases_sha256']}")
        if meta.get("pool_sha256") != prepared.pool.sha256:
            raise SystemExit(f"run used perf pool {meta.get('pool_sha256')}, site has {prepared.pool.sha256}")
        unknown = set(meta["matrix_cases"]) - {m.id for m in site.matrix}
        if unknown:
            raise SystemExit(f"run measured matrix cases the site does not define: {sorted(unknown)}")
        if harness_request and set(meta["matrix_cases"]) != {e.id for e in entries}:
            raise SystemExit("run measured a different matrix than --request asks for")
        gathered = {label: read_json(out / "raw" / f"{label}.json")
                    for label in quality.ARMS}
        return judge_and_decide(site, suite, out, meta, gathered, prepared, gates,
                                harness_request, args.write_result, args.seed)

    probe_rows = quality.select_suite(prepared.rows, suite.quality_per_bucket)
    out = Path(args.out).resolve()
    (out / "raw").mkdir(parents=True, exist_ok=True)
    meta = {"order": args.order, "suite": suite.name, "matrix_cases": [e.id for e in entries],
            "quality_cases": sorted(r["id"] for r in probe_rows),
            "cases_sha256": prepared.lock["cases_sha256"], "pool_sha256": prepared.pool.sha256,
            "site_sha256": site.sha256, "probe": probe_settings(prepared.lock, suite)}
    write_json(out / "raw" / "meta.json", meta)
    repos = {
        "A": str(Path(args.baseline_repo).resolve()),
        "B": str(Path(args.candidate_repo).resolve()),
    }
    if args.clean_arm_cache:
        for side in ("A", "B"):
            for d in site.server.render(site.server.arm_dirs, repos[side], f"{site.name}-clean", side):
                path = Path(d)
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                    path.mkdir(parents=True, exist_ok=True)
    sequences = {"asc": entries, "desc": entries[::-1]}
    prompts = perf_pool.plan(prepared.pool.rows, entries, site.perf.warmup_waves, site.perf.waves)
    probe_lock = {**prepared.lock, "probe": meta["probe"]}
    gathered = {}
    for label, side, direction in ORDERS[args.order]:
        samples, outputs, coverage = run_session(site, repos[side], side, f"{site.name}-ab-{label.lower()}",
                                                 sequences[direction], prompts[label], probe_rows,
                                                 probe_lock, prepared.pool.lock, out)
        arm_record = {"repo": repos[side], "samples": samples, "outputs": outputs}
        if coverage is not None:
            arm_record["coverage"] = coverage
        gathered[label] = arm_record
        write_json(out / "raw" / f"{label}.json", gathered[label])
    return judge_and_decide(site, suite, out, meta, gathered, prepared, gates, harness_request,
                            args.write_result, args.seed)


if __name__ == "__main__":
    sys.exit(main())
