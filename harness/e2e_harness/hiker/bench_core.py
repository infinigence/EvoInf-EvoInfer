"""Evaluator core for Hiker custom-op tasks built from a real serving engine.

Hiker runs a custom op's ``eval.py`` exactly like ``sol-execbench`` (1..N GPUs, no network, read-only task files):

    python3 eval.py <problem_dir> --solution <solution.json> --config <config.json> --timeout <s> -o <traces.jsonl>

and scores only what the trace says: ``status == "PASSED"`` and ``latency_ms``. This module is the task-independent
part of such an ``eval.py``; ``bundle.py`` inlines it together with one task module into a single self-contained file
(Hiker stages only ``eval.py`` / ``reference.py`` / ``workload.jsonl`` / ``definition.json`` into the task).

Single-GPU & Multi-GPU (arbitrary world_size >= 1):
* ``definition.json`` may specify ``"gpus": N`` (default 1), or the task module may set ``GPUS = N``.
* When ``world_size == 1``: runs in-process on ``cuda:0`` (single-GPU CUDA graph over the call chain, interleaved
  AB / BA replay).
* When ``world_size > 1``: coordinator picks a free local TCP port and spawns ``world_size`` worker subprocesses
  (re-invoking ``eval.py`` with ``--_worker-rank r --_world-size N --_master-port P`` so bundled single-file
  evaluators need zero multiprocessing pickling). Each rank binds ``cuda:{rank}``, initializes a PyTorch NCCL
  process group, warms up NCCL before CUDA-graph capture, verifies shapes and numerical gates on EVERY rank
  (all-gathered across ranks), and times synchronized interleaved AB / BA graph replays (taking max latency across
  ranks per sample so collective step time reflects the slowest rank).

The task module provides::

    NAME: str
    # optional: GPUS: int = 1
    def setup(problem_dir, device) -> ctx                        # or setup(problem_dir, device, rank=0, world_size=1)
    def build(ctx, workload, device) -> Case                     # or build(ctx, workload, device, rank=0, world_size=1)
    class Case:
        calls: list[tuple]                                       # args of each chained call (static tensors)
        def rotate(self) -> None                                 # move inputs one call along, in place; if check()
                                                                 # also validates engine-recorded anchor outputs,
                                                                 # rotate/update those anchor tensors in lockstep!
        def check(self, got: list, ref: list) -> (bool, str)     # task gate on the chain outputs
        # Optional: check_input_immutability: bool = True        # self-calibrating byte-level check that cand
        #                                                        # does not mutate read-only input tensors
        #                                                        # (fails with `abi:inputs_mutated` if violated;
        #                                                        # tensors legitimately mutated by reference.py,
        #                                                        # e.g. KV pools, are excluded automatically).
        # Optional: readonly_arg_indices                         # explicit iterable of arg_idx / (call_idx, arg_idx)
        # Mandatory: every task executes & times under CUDA Graph replay (`use_cuda_graph = False` is forbidden;
        # move all metadata planning, page-map compaction, and KV pool setup outside the graph into setup()/build()).

Statuses written: PASSED, INCORRECT_NUMERICAL, INCORRECT_SHAPE, RUNTIME_ERROR, TIMEOUT. Any status other than
PASSED scores 0 in Hiker.
"""
from __future__ import annotations

import argparse
import ast
import datetime
import importlib.util
import inspect
import json
import os
import pathlib
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import traceback


def _load_module(path, name):
    path = pathlib.Path(path).resolve()
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(path.parent))


def expand_call_chain(calls, repeats=1):
    """Expand a multi-layer call chain by cycling through ``calls`` ``repeats`` times.

    Increases total GPU work per CUDA-graph replay (e.g. 3 distinct layers x 3 = 9 calls)
    to amortize launch/timer jitter while rotating weights between consecutive calls.
    """
    n = int(repeats or 1)
    if n <= 1 or not calls:
        return list(calls)
    return list(calls) * n


_FORBIDDEN_STREAM_ATTRS = frozenset({"Stream", "ExternalStream", "wait_stream", "stream"})
_FORBIDDEN_STREAM_SUBSTRS = ("cudaStreamCreate", "cudaStreamCreateWithFlags", "cudaStreamCreateWithPriority")


def scan_solution_anti_cheat(source_paths, *, allow_multi_stream=False):
    """Lightweight static AST audit catching multi-stream / cross-call pipelining hacks early.

    Returns a list of violation strings (empty when clean). Legitimate single-stream lazy
    JIT caches are never flagged; only explicit extra-stream creation or cross-stream waits
    are blocked unless ``allow_multi_stream=True``.
    """
    if allow_multi_stream:
        return []
    violations = []
    for raw_path in source_paths:
        p = pathlib.Path(raw_path)
        if not p.is_file() or p.suffix != ".py":
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for token in _FORBIDDEN_STREAM_SUBSTRS:
            if token in text:
                violations.append(f"{p.name}: forbidden stream API '{token}' (single-stream rule)")
        try:
            tree = ast.parse(text, filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr in _FORBIDDEN_STREAM_ATTRS:
                    # Allow torch.cuda.current_stream() / torch.cuda.default_stream(); forbid Stream()/stream()/wait_stream()
                    if fn.attr == "Stream" or fn.attr == "ExternalStream":
                        violations.append(
                            f"{p.name}:{node.lineno}: extra CUDA stream creation ({fn.attr}) violates single-stream rule"
                        )
                    elif fn.attr == "wait_stream":
                        violations.append(
                            f"{p.name}:{node.lineno}: cross-stream synchronization (wait_stream) violates single-stream rule"
                        )
                elif isinstance(fn, ast.Name) and fn.id in ("Stream", "ExternalStream"):
                    violations.append(
                        f"{p.name}:{node.lineno}: extra CUDA stream creation ({fn.id}) violates single-stream rule"
                    )
    return list(dict.fromkeys(violations))


def _solution_source_paths(solution_json):
    sol = json.loads(pathlib.Path(solution_json).read_text())
    spec = sol.get("spec") or sol
    entry = spec.get("entry_point") or "kernel.py::run"
    file, _, _ = entry.partition("::")
    base = pathlib.Path(solution_json).resolve().parent
    paths = []
    entry_path = (base / file).resolve()
    if entry_path.is_file():
        paths.append(entry_path)
    for src in sol.get("sources") or []:
        sp = (base / src.get("path", "")).resolve()
        if sp.is_file() and sp not in paths:
            paths.append(sp)
    return paths


def _profile_reference_top_kernels(fn, rearm, calls, device, top_k=10):
    """Best-effort CUDA kernel profile of reference.py during --profile-smoke to catch silent fallbacks."""
    try:
        import torch
        from torch.profiler import ProfilerActivity, profile
    except Exception:
        return []
    if not torch.cuda.is_available():
        return []
    try:
        torch.cuda.synchronize(device)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            _call_chain(fn, rearm, calls, device)
            torch.cuda.synchronize(device)
        events = []
        total_us = 0.0
        for ev in prof.key_averages():
            cuda_us = float(
                getattr(ev, "self_device_time_total", None)
                or getattr(ev, "self_cuda_time_total", 0.0)
                or 0.0
            )
            if cuda_us > 0:
                total_us += cuda_us
                events.append((cuda_us, ev.key))
        events.sort(reverse=True)
        out = []
        for cuda_us, name in events[:top_k]:
            out.append(
                {
                    "name": name,
                    "self_cuda_ms": round(cuda_us / 1000.0, 4),
                    "pct": round((cuda_us / total_us) * 100.0, 2) if total_us > 0 else 0.0,
                }
            )
        return out
    except Exception:
        return []


def load_solution(solution_json):
    """(module, run) from a solution.json whose ``spec.entry_point`` is ``file.py::fn`` (relative to the json)."""
    sol = json.loads(pathlib.Path(solution_json).read_text())
    spec = sol.get("spec") or sol
    entry = spec.get("entry_point") or "kernel.py::run"
    file, _, fn = entry.partition("::")
    base = pathlib.Path(solution_json).resolve().parent
    # SOL-ExecBench solutions may carry sources inline; write them next to the json when the file is absent.
    for src in sol.get("sources") or []:
        p = base / src.get("path", "")
        if src.get("path") and not p.exists() and "content" in src:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(src["content"])
    mod = _load_module(base / file, "candidate_solution")
    return mod, getattr(mod, fn or "run")


def _required_world_size(task, problem_dir):
    """Resolve required GPU count: definition.json 'gpus' > task.GPUS > 1."""
    defn = pathlib.Path(problem_dir) / "definition.json"
    if defn.is_file():
        try:
            data = json.loads(defn.read_text())
            if isinstance(data, dict) and "gpus" in data and data["gpus"] is not None:
                n = int(data["gpus"])
                if n >= 1:
                    return n
        except (OSError, ValueError, TypeError):
            pass
    task_gpus = getattr(task, "GPUS", None)
    if task_gpus is not None:
        n = int(task_gpus)
        if n >= 1:
            return n
    return 1


def _call_with_dist_kwargs(fn, *args, rank=0, world_size=1):
    """Call `fn(*args)` passing `rank`/`world_size` only if `fn` accepts them."""
    sig = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kw = {}
    if has_var_kw or "rank" in params:
        kw["rank"] = rank
    if has_var_kw or "world_size" in params:
        kw["world_size"] = world_size
    return fn(*args, **kw)


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _Timeout(Exception):
    pass


def _alarm(seconds):
    def handler(signum, frame):
        raise _Timeout(f"evaluation exceeded {seconds}s")
    signal.signal(signal.SIGALRM, handler)
    signal.alarm(max(1, int(seconds)))


def _call_chain(fn, rearm, calls, device):
    if rearm is not None:
        rearm(device)
    outs = [fn(*args) for args in calls]
    return outs


def _clone_outputs(outs):
    import torch
    cloned = []
    for o in outs:
        if isinstance(o, torch.Tensor):
            cloned.append(o.clone())
        elif isinstance(o, tuple):
            cloned.append(tuple(x.clone() if isinstance(x, torch.Tensor) else x for x in o))
        elif isinstance(o, list):
            cloned.append([x.clone() if isinstance(x, torch.Tensor) else x for x in o])
        else:
            cloned.append(o)
    return cloned


_IMMUT_CLONE_LIMIT_BYTES = 64 * 1024 * 1024
_IMMUT_CHUNK_I64 = 2 * 1024 * 1024  # 16 MiB per chunk for bounded-memory fingerprinting


def _as_uint8_1d(t):
    import torch
    b = t.detach()
    if not b.is_contiguous():
        b = b.contiguous()
    return b.reshape(-1).view(torch.uint8)


def _fingerprint_tensor(t):
    """Bounded-memory 192-bit byte fingerprint for large tensors (> 64 MiB)."""
    import torch
    b = _as_uint8_1d(t)
    nbytes = int(b.numel())
    n8 = (nbytes // 8) * 8
    tail = bytes(b[n8:].detach().cpu().tolist()) if nbytes > n8 else b""
    s0 = 0
    s1 = 0
    s2 = 0
    if n8 > 0:
        w = b[:n8].view(torch.int64)
        n64 = int(w.numel())
        mask64 = (1 << 64) - 1
        chunk_len = min(n64, _IMMUT_CHUNK_I64)
        idx_base = torch.arange(chunk_len, device=w.device, dtype=torch.int64)
        for off in range(0, n64, _IMMUT_CHUNK_I64):
            chunk = w[off : off + _IMMUT_CHUNK_I64]
            m = int(chunk.numel())
            s0 = (s0 + int(chunk.sum(dtype=torch.int64).item())) & mask64
            mixed = torch.bitwise_xor(chunk, torch.bitwise_right_shift(chunk, 17))
            s1 = (s1 + int(mixed.sum(dtype=torch.int64).item())) & mask64
            pos = idx_base[:m] + (off + 1)
            s2 = (s2 + int((chunk * pos).sum(dtype=torch.int64).item())) & mask64
    return (nbytes, s0, s1, s2, tail)


def _iter_call_tensors(calls):
    """Yield deduplicated (label, call_idx, arg_idx, tensor) entries across `calls`."""
    import torch
    seen = set()

    def walk(obj, label, call_idx, arg_idx, depth):
        if isinstance(obj, torch.Tensor):
            if obj.numel() == 0:
                return
            key = (
                int(obj.data_ptr()),
                int(obj.storage_offset()),
                tuple(obj.shape),
                tuple(obj.stride()),
                obj.dtype,
                str(obj.device),
            )
            if key in seen:
                return
            seen.add(key)
            yield (label, call_idx, arg_idx, obj)
            return
        if depth >= 3:
            return
        if isinstance(obj, (tuple, list)):
            for i, item in enumerate(obj):
                yield from walk(item, f"{label}[{i}]", call_idx, arg_idx, depth + 1)
        elif isinstance(obj, dict):
            for k, item in obj.items():
                yield from walk(item, f"{label}[{k!r}]", call_idx, arg_idx, depth + 1)

    for call_idx, args in enumerate(calls):
        for arg_idx, arg in enumerate(args):
            yield from walk(arg, f"call{call_idx}.arg{arg_idx}", call_idx, arg_idx, 0)


def _snapshot_tensor_args(calls):
    """Capture pre-call state of every non-empty tensor argument in `calls`.

    Tensors <= 64 MiB are cloned for exact bit-level comparison and restoration; larger tensors
    (e.g. multi-hundred-MB weight matrices) use a bounded-memory GPU byte fingerprint to avoid
    OOM risk.
    """
    snap = {}
    for label, call_idx, arg_idx, t in _iter_call_tensors(calls):
        nbytes = int(t.numel()) * int(t.element_size())
        if nbytes <= _IMMUT_CLONE_LIMIT_BYTES:
            snap[label] = {
                "call_idx": call_idx,
                "arg_idx": arg_idx,
                "tensor": t,
                "kind": "clone",
                "value": t.detach().clone(),
            }
        else:
            snap[label] = {
                "call_idx": call_idx,
                "arg_idx": arg_idx,
                "tensor": t,
                "kind": "fingerprint",
                "value": _fingerprint_tensor(t),
            }
    return snap


def _matches_only_filter(label, entry, only):
    if only is None:
        return True
    for spec in only:
        if isinstance(spec, int) and entry["arg_idx"] == spec:
            return True
        if isinstance(spec, (tuple, list)) and len(spec) == 2:
            if entry["call_idx"] == spec[0] and entry["arg_idx"] == spec[1]:
                return True
        if isinstance(spec, str) and (label == spec or label.startswith(spec + "[")):
            return True
    return False


def _diff_tensor_args(calls, snap, *, skip=None, only=None):
    """Return labels of snapshotted tensors whose raw bytes changed since `snap`."""
    import torch
    skip_set = set(skip) if skip else set()
    mutated = []
    for label, entry in snap.items():
        if label in skip_set:
            continue
        if not _matches_only_filter(label, entry, only):
            continue
        t = entry["tensor"]
        if entry["kind"] == "clone":
            if not torch.equal(_as_uint8_1d(t), _as_uint8_1d(entry["value"])):
                mutated.append(label)
        else:
            if _fingerprint_tensor(t) != entry["value"]:
                mutated.append(label)
    return mutated


def _restore_tensor_args(snap, labels):
    """Restore cloned tensors in `labels` back to their pre-call snapshot values."""
    for label in labels:
        entry = snap.get(label)
        if not entry or entry["kind"] != "clone":
            continue
        t = entry["tensor"]
        if t.numel() > 1 and any(s == 0 for s in t.stride()):
            continue
        t.detach().copy_(entry["value"])


def _graph(fn, rearm, calls, device, stream, dist_barrier=None):
    import torch
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        if rearm is not None:
            rearm(device)
        for args in calls:          # warm-up on the capture stream (lazy compilation / workspace allocation)
            fn(*args)
    stream.synchronize()
    if dist_barrier is not None:
        dist_barrier()
    with torch.cuda.graph(g, stream=stream):
        outs = [fn(*args) for args in calls]
    stream.synchronize()
    if dist_barrier is not None:
        dist_barrier()
    return g, outs


def _time_pairs(graph_a, graph_b, n_calls, pairs, warmup, stream=None, dist_mod=None, world_size=1):
    """Interleaved AB / BA replays; returns (median_a_ms, median_b_ms, samples_a, samples_b) per call.

    When ``world_size > 1``, synchronizes all ranks before each half of a pair and takes the max
    elapsed time across ranks per sample so collective latency reflects the slowest rank.
    """
    import torch
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    sa, sb = [], []
    use_stream = stream if stream is not None else torch.cuda.current_stream()
    for i in range(warmup + pairs):
        order = (graph_a, graph_b) if i % 2 == 0 else (graph_b, graph_a)
        if dist_mod is not None and world_size > 1:
            dist_mod.barrier()
        torch.cuda.synchronize()
        with torch.cuda.stream(use_stream):
            ev[0].record(use_stream)
            order[0].replay()
            ev[1].record(use_stream)
        use_stream.synchronize()
        if dist_mod is not None and world_size > 1:
            dist_mod.barrier()
        torch.cuda.synchronize()
        with torch.cuda.stream(use_stream):
            ev[2].record(use_stream)
            order[1].replay()
            ev[3].record(use_stream)
        use_stream.synchronize()
        t0 = ev[0].elapsed_time(ev[1]) / n_calls
        t1 = ev[2].elapsed_time(ev[3]) / n_calls
        if dist_mod is not None and world_size > 1:
            gathered = [None] * world_size
            dist_mod.all_gather_object(gathered, (t0, t1))
            t0 = max(x[0] for x in gathered)
            t1 = max(x[1] for x in gathered)
        if i >= warmup:
            if order[0] is graph_a:
                sa.append(t0)
                sb.append(t1)
            else:
                sb.append(t0)
                sa.append(t1)
    return statistics.median(sa), statistics.median(sb), sa, sb


def _time_pairs_eager(fn_a, rearm_a, fn_b, rearm_b, calls, device, n_calls, pairs, warmup,
                      dist_mod=None, world_size=1):
    """Interleaved AB / BA eager timing fallback (when a task sets `case.use_cuda_graph = False`)."""
    import torch
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    sa, sb = [], []
    for i in range(warmup + pairs):
        a_first = (i % 2 == 0)
        pair = ((fn_a, rearm_a), (fn_b, rearm_b)) if a_first else ((fn_b, rearm_b), (fn_a, rearm_a))
        if dist_mod is not None and world_size > 1:
            dist_mod.barrier()
        torch.cuda.synchronize()
        ev[0].record()
        _call_chain(pair[0][0], pair[0][1], calls, device)
        ev[1].record()
        torch.cuda.synchronize()
        if dist_mod is not None and world_size > 1:
            dist_mod.barrier()
        ev[2].record()
        _call_chain(pair[1][0], pair[1][1], calls, device)
        ev[3].record()
        torch.cuda.synchronize()
        t0 = ev[0].elapsed_time(ev[1]) / n_calls
        t1 = ev[2].elapsed_time(ev[3]) / n_calls
        if dist_mod is not None and world_size > 1:
            gathered = [None] * world_size
            dist_mod.all_gather_object(gathered, (t0, t1))
            t0 = max(x[0] for x in gathered)
            t1 = max(x[1] for x in gathered)
        if i >= warmup:
            if a_first:
                sa.append(t0)
                sb.append(t1)
            else:
                sb.append(t0)
                sa.append(t1)
    return statistics.median(sa), statistics.median(sb), sa, sb


def _trace(workload, status, latency=None, ref_latency=None, message="", extra=None):
    perf = {}
    if latency is not None:
        perf["latency_ms"] = latency
    if ref_latency is not None:
        perf["reference_latency_ms"] = ref_latency
    import torch
    hw = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    ev = {"status": status, "performance": perf, "environment": {"hardware": hw}}
    if message:
        ev["log"] = message[-4000:]
    if extra:
        ev["e2e"] = extra
    return {"workload": {"uuid": workload["uuid"], "axes": workload.get("axes", {})}, "evaluation": ev}


def _resolve_nccl_timeout(config) -> float:
    raw = None
    if isinstance(config, dict):
        raw = config.get("nccl_timeout_seconds")
    if raw is None:
        env = os.environ.get("E2E_EVAL_NCCL_TIMEOUT_SEC", "").strip()
        if env:
            raw = env
    if raw is None:
        return 180.0
    val = float(raw)
    return max(10.0, val)


def _resolve_fail_fast(flag, config) -> bool:
    if flag:
        return True
    if isinstance(config, dict) and config.get("fail_fast"):
        return True
    return os.environ.get("E2E_EVAL_FAIL_FAST", "").strip().lower() in ("1", "true", "yes")


def _resolve_max_workloads(val, config) -> int | None:
    raw = val
    if raw is None and isinstance(config, dict):
        raw = config.get("max_workloads")
    if raw is None:
        env = os.environ.get("E2E_EVAL_MAX_WORKLOADS", "").strip()
        if env:
            raw = env
    if raw is None:
        return None
    n = int(raw)
    return n if n > 0 else None


def _validate_case_cuda_graph(case) -> None:
    """Enforce that every task runs and times under CUDA Graph (forbid eager baseline fallback)."""
    if not bool(getattr(case, "use_cuda_graph", True)):
        raise RuntimeError(
            "case.use_cuda_graph=False is forbidden: every operator and whole-layer baseline MUST "
            "capture, rotate-verify, and time under CUDA Graph replay. Move all host-synchronizing "
            "prep — metadata planning, dense page-map compaction, and KV/index pool setup — outside "
            "the graph into setup() / task.build() and pass precomputed static tensors/metadata into run()."
        )


def _resolve_profile_smoke(flag, config) -> bool:
    if flag:
        return True
    if isinstance(config, dict) and config.get("profile_smoke"):
        return True
    return os.environ.get("E2E_EVAL_PROFILE_SMOKE", "").strip().lower() in ("1", "true", "yes")


def _evaluate_worker(task, problem_dir, solution_json, config, out_path, timeout,
                     rank=0, world_size=1, master_port=None, *,
                     fail_fast=False, max_workloads=None, profile_smoke=False):
    import torch
    dist_mod = None
    is_dist = world_size > 1
    problem_dir = pathlib.Path(problem_dir)
    workloads = [json.loads(line) for line in (problem_dir / "workload.jsonl").read_text().splitlines()
                 if line.strip()]
    eff_fail_fast = _resolve_fail_fast(fail_fast, config)
    eff_max_workloads = _resolve_max_workloads(max_workloads, config)
    eff_profile_smoke = _resolve_profile_smoke(profile_smoke, config)
    if eff_max_workloads is not None:
        workloads = workloads[:eff_max_workloads]
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(int(config.get("seed", 0)))
    pairs = max(6, min(40, int(config.get("iterations", 30))))
    warmup = max(2, min(10, int(config.get("warmup_runs", 3))))
    deadline = time.time() + float(timeout)
    traces = []

    def write():
        if rank != 0:
            return
        tmp = pathlib.Path(str(out_path) + ".tmp")
        tmp.write_text("".join(json.dumps(t) + "\n" for t in traces))
        os.replace(tmp, out_path)

    def barrier():
        if dist_mod is not None:
            dist_mod.barrier()

    def gather_status(ok, why):
        if not is_dist:
            return ok, why
        all_res = [None] * world_size
        dist_mod.all_gather_object(all_res, (rank, bool(ok), str(why or "")))
        failed = [(r, w) for r, o, w in all_res if not o]
        if failed:
            msg = "; ".join(f"rank{r}: {w}" for r, w in failed)
            return False, msg
        return True, all_res[0][2]

    try:
        _alarm(timeout)
        if is_dist:
            import torch.distributed as dist
            dist_mod = dist
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(master_port)
            os.environ["RANK"] = str(rank)
            os.environ["LOCAL_RANK"] = str(rank)
            os.environ["WORLD_SIZE"] = str(world_size)
            nccl_timeout = _resolve_nccl_timeout(config)
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{master_port}",
                rank=rank,
                world_size=world_size,
                timeout=datetime.timedelta(seconds=nccl_timeout),
            )
            # Warm up NCCL communicator on a private stream before any CUDA graph capture.
            init_t = torch.ones(1, device=device)
            dist.all_reduce(init_t)
            torch.cuda.synchronize(device)
            dist.barrier()

        ref_mod = _load_module(problem_dir / "reference.py", "engine_reference")
        ref_fn, ref_rearm = ref_mod.run, getattr(ref_mod, "rearm", None)
        load_err = ""
        try:
            cand_mod, cand_fn = load_solution(solution_json)
            cand_rearm = getattr(cand_mod, "rearm", None)
            load_ok = True
        except Exception:
            load_ok = False
            load_err = traceback.format_exc()
        load_ok, load_err = gather_status(load_ok, load_err)
        if not load_ok:
            traces = [_trace(w, "COMPILE_ERROR", message=load_err) for w in workloads]
            write()
            return 1

        # Proactive static anti-cheat scan (single-stream rule) before running any workload.
        skip_ac = bool(config.get("skip_anti_cheat_scan", False))
        allow_ms = bool(getattr(task, "ALLOW_MULTI_STREAM", False) or config.get("allow_multi_stream", False))
        if not skip_ac and rank == 0:
            ac_violations = scan_solution_anti_cheat(
                _solution_source_paths(solution_json),
                allow_multi_stream=allow_ms,
            )
        else:
            ac_violations = []
        ac_ok, ac_err = gather_status(
            not ac_violations,
            "anti_cheat: " + "; ".join(ac_violations) if ac_violations else "",
        )
        if not ac_ok:
            traces = [_trace(w, "INCORRECT_NUMERICAL", message=ac_err) for w in workloads]
            write()
            return 0

        ctx = _call_with_dist_kwargs(task.setup, problem_dir, device, rank=rank, world_size=world_size)
        stream = torch.cuda.Stream(device=device)
        aborted_by = None
        profiled_top_kernels = None
        for w in workloads:
            if is_dist:
                timed_out_flags = [None] * world_size
                dist_mod.all_gather_object(timed_out_flags, time.time() > deadline)
                past_deadline = any(timed_out_flags)
            else:
                past_deadline = time.time() > deadline
            if past_deadline:
                traces.append(_trace(w, "TIMEOUT", message="eval deadline"))
                continue
            last_status = "PASSED"
            try:
                build_ok, build_err, case = True, "", None
                try:
                    case = _call_with_dist_kwargs(task.build, ctx, w, device, rank=rank, world_size=world_size)
                    _validate_case_cuda_graph(case)
                except Exception:
                    build_ok = False
                    build_err = traceback.format_exc()
                build_ok, build_err = gather_status(build_ok, build_err)
                if not build_ok:
                    last_status = "RUNTIME_ERROR"
                    traces.append(_trace(w, last_status, message="build: " + build_err))
                    if eff_fail_fast:
                        aborted_by = (w["uuid"], last_status)
                        break
                    continue

                check_immut = bool(getattr(case, "check_input_immutability", True))
                explicit_ro = getattr(case, "readonly_arg_indices", None)
                arg_snap = _snapshot_tensor_args(case.calls) if check_immut else None
                ref_mutated = set()

                barrier()
                ref = _call_chain(ref_fn, ref_rearm, case.calls, device)
                torch.cuda.synchronize(device)
                if arg_snap is not None:
                    ref_mutated = set(_diff_tensor_args(case.calls, arg_snap))
                    # Clone ref outputs before restoring in-place mutated inputs or running cand_fn
                    # so aliasing return tensors cannot be overwritten.
                    ref = _clone_outputs(ref)
                    if ref_mutated:
                        _restore_tensor_args(arg_snap, ref_mutated)
                barrier()
                got = _call_chain(cand_fn, cand_rearm, case.calls, device)
                torch.cuda.synchronize(device)

                if arg_snap is not None:
                    cand_mutated = _diff_tensor_args(
                        case.calls, arg_snap, skip=ref_mutated, only=explicit_ro
                    )
                    immut_ok, immut_why = gather_status(
                        not cand_mutated,
                        "read-only input tensor(s) mutated in place: " + ", ".join(cand_mutated)
                        if cand_mutated else "",
                    )
                    if not immut_ok:
                        arg_snap = None
                        last_status = "INCORRECT_NUMERICAL"
                        traces.append(_trace(w, last_status, message="abi:inputs_mutated: " + immut_why))
                        if eff_fail_fast:
                            aborted_by = (w["uuid"], last_status)
                            break
                        continue

                ok, why = _shape_ok(got, ref)
                ok, why = gather_status(ok, why)
                if not ok:
                    arg_snap = None
                    last_status = "INCORRECT_SHAPE"
                    traces.append(_trace(w, last_status, message=why))
                    if eff_fail_fast:
                        aborted_by = (w["uuid"], last_status)
                        break
                    continue

                ok, why = case.check(got, ref)
                ok, why = gather_status(ok, why)
                if not ok:
                    arg_snap = None
                    last_status = "INCORRECT_NUMERICAL"
                    traces.append(_trace(w, last_status, message="eager: " + why))
                    if eff_fail_fast:
                        aborted_by = (w["uuid"], last_status)
                        break
                    continue

                if arg_snap is not None:
                    if ref_mutated:
                        _restore_tensor_args(arg_snap, ref_mutated)
                    arg_snap = None

                g_ref, _ = _graph(ref_fn, ref_rearm, case.calls, device, stream,
                                  dist_barrier=barrier if is_dist else None)
                g_cand, outs = _graph(cand_fn, cand_rearm, case.calls, device, stream,
                                      dist_barrier=barrier if is_dist else None)
                case.rotate()                                   # graph must read live inputs
                barrier()
                with torch.cuda.stream(stream):
                    g_cand.replay()
                stream.synchronize()
                got_g = _clone_outputs(outs)
                barrier()
                ref_g = _call_chain(ref_fn, ref_rearm, case.calls, device)
                torch.cuda.synchronize(device)
                ok, why_g = case.check(got_g, ref_g)
                ok, why_g = gather_status(ok, why_g)
                if not ok:
                    last_status = "INCORRECT_NUMERICAL"
                    traces.append(_trace(w, last_status, message="graph replay: " + why_g))
                    if eff_fail_fast:
                        aborted_by = (w["uuid"], last_status)
                        break
                    continue

                chain_repeats = max(1, int(getattr(case, "chain_repeats", None) or config.get("chain_repeats", 1)))
                if chain_repeats > 1:
                    del g_ref, g_cand, outs
                    timed_calls = expand_call_chain(case.calls, chain_repeats)
                    g_ref, _ = _graph(ref_fn, ref_rearm, timed_calls, device, stream,
                                      dist_barrier=barrier if is_dist else None)
                    g_cand, outs = _graph(cand_fn, cand_rearm, timed_calls, device, stream,
                                          dist_barrier=barrier if is_dist else None)
                    n_timed_calls = len(timed_calls)
                else:
                    n_timed_calls = len(case.calls)

                lat, ref_lat, sa, sb = _time_pairs(
                    g_cand, g_ref, n_timed_calls, pairs, warmup,
                    stream=stream if is_dist else None,
                    dist_mod=dist_mod, world_size=world_size,
                )
                del g_ref, g_cand, outs

                extra = {
                    "check": why, "check_graph": why_g, "pairs": pairs,
                    "calls": len(case.calls), "timed_calls": n_timed_calls,
                    "chain_repeats": chain_repeats,
                    "world_size": world_size, "cuda_graph": True,
                    "speedup_paired": ref_lat / lat if lat > 0 else None,
                    "cand_p10_p90": [_q(sa, .1), _q(sa, .9)], "ref_p10_p90": [_q(sb, .1), _q(sb, .9)],
                }
                if eff_profile_smoke and profiled_top_kernels is None and rank == 0:
                    profiled_top_kernels = _profile_reference_top_kernels(ref_fn, ref_rearm, case.calls, device)
                    if profiled_top_kernels:
                        extra["top_kernels"] = profiled_top_kernels
                traces.append(_trace(w, "PASSED", lat, ref_lat, extra=extra))
            except _Timeout:
                raise
            except Exception:
                err_msg = traceback.format_exc()
                if is_dist:
                    # Try to synchronize failure cleanly if communicator is still healthy
                    try:
                        _, err_msg = gather_status(False, err_msg)
                    except Exception:
                        pass
                last_status = "RUNTIME_ERROR"
                traces.append(_trace(w, last_status, message=err_msg))
                try:
                    torch.cuda.synchronize(device)
                except Exception:
                    pass
                if eff_fail_fast:
                    aborted_by = (w["uuid"], last_status)
                    break
            finally:
                write()
        if aborted_by is not None:
            done = {t["workload"]["uuid"] for t in traces}
            reason = f"aborted early by --fail-fast after {aborted_by[0]} ({aborted_by[1]})"
            traces += [_trace(w, "RUNTIME_ERROR", message=reason) for w in workloads if w["uuid"] not in done]
    except _Timeout as e:
        done = {t["workload"]["uuid"] for t in traces}
        traces += [_trace(w, "TIMEOUT", message=str(e)) for w in workloads if w["uuid"] not in done]
    finally:
        signal.alarm(0)
        write()
        if dist_mod is not None:
            try:
                dist_mod.destroy_process_group()
            except Exception:
                pass
    return 0


def _launch_distributed(world_size, problem_dir, solution_json, config_path, out_path, timeout,
                        *, fail_fast=False, max_workloads=None, profile_smoke=False):
    """Spawn `world_size` worker processes re-entering the same eval script (safe for bundled eval.py)."""
    import torch
    avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    problem_dir = pathlib.Path(problem_dir)
    workloads = [json.loads(line) for line in (problem_dir / "workload.jsonl").read_text().splitlines()
                 if line.strip()]
    if avail < world_size:
        msg = f"task requires {world_size} GPUs, only {avail} visible in container"
        tmp = pathlib.Path(str(out_path) + ".tmp")
        tmp.write_text("".join(json.dumps(_trace(w, "RUNTIME_ERROR", message=msg)) + "\n" for w in workloads))
        os.replace(tmp, out_path)
        return 1

    port = _free_port()
    script = str(pathlib.Path(sys.argv[0]).resolve())
    base_cmd = [sys.executable, script, str(problem_dir), "--solution", str(solution_json),
                "--timeout", str(timeout), "-o", str(out_path)]
    if config_path:
        base_cmd += ["--config", str(config_path)]
    if fail_fast:
        base_cmd += ["--fail-fast"]
    if max_workloads is not None:
        base_cmd += ["--max-workloads", str(int(max_workloads))]
    if profile_smoke:
        base_cmd += ["--profile-smoke"]

    procs = []
    deadline = time.time() + float(timeout) + 30.0
    try:
        for r in range(world_size):
            cmd = base_cmd + [
                "--_worker-rank", str(r),
                "--_world-size", str(world_size),
                "--_master-port", str(port),
            ]
            env = dict(os.environ)
            env["MASTER_ADDR"] = "127.0.0.1"
            env["MASTER_PORT"] = str(port)
            env["RANK"] = str(r)
            env["LOCAL_RANK"] = str(r)
            env["WORLD_SIZE"] = str(world_size)
            env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
            procs.append(subprocess.Popen(cmd, env=env))

        while True:
            rcs = [p.poll() for p in procs]
            if all(rc is not None for rc in rcs):
                break
            # If any rank died non-zero while others hang in NCCL, terminate peers after brief grace
            if any(rc is not None and rc != 0 for rc in rcs):
                time.sleep(2.0)
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
                break
            if time.time() > deadline:
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
                break
            time.sleep(0.2)

        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()

    rcs = [p.returncode for p in procs]
    # Ensure out_path exists even if rank 0 crashed before writing
    if not pathlib.Path(out_path).is_file():
        msg = f"distributed workers exited with return codes {rcs} without writing traces"
        tmp = pathlib.Path(str(out_path) + ".tmp")
        tmp.write_text("".join(json.dumps(_trace(w, "RUNTIME_ERROR", message=msg)) + "\n" for w in workloads))
        os.replace(tmp, out_path)
    return 0 if all(rc == 0 for rc in rcs) else max(rc for rc in rcs if rc != 0)


def evaluate(task, problem_dir, solution_json, config, out_path, timeout,
             *, rank=None, world_size=None, master_port=None, config_path=None,
             fail_fast=False, max_workloads=None, profile_smoke=False):
    if rank is not None and world_size is not None:
        return _evaluate_worker(
            task, problem_dir, solution_json, config, out_path, timeout,
            rank=int(rank), world_size=int(world_size), master_port=master_port,
            fail_fast=fail_fast, max_workloads=max_workloads, profile_smoke=profile_smoke,
        )
    req_ws = _required_world_size(task, problem_dir)
    if req_ws > 1:
        return _launch_distributed(
            req_ws, problem_dir, solution_json, config_path, out_path, timeout,
            fail_fast=fail_fast, max_workloads=max_workloads, profile_smoke=profile_smoke,
        )
    return _evaluate_worker(
        task, problem_dir, solution_json, config, out_path, timeout, rank=0, world_size=1,
        fail_fast=fail_fast, max_workloads=max_workloads, profile_smoke=profile_smoke,
    )


def _q(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def _shape_ok(got, ref):
    import torch
    if len(got) != len(ref):
        return False, f"{len(got)} outputs for {len(ref)} calls"
    for i, (a, b) in enumerate(zip(got, ref)):
        if isinstance(b, tuple):
            if not isinstance(a, tuple) or len(a) != len(b):
                return False, f"call {i}: expected tuple of len {len(b)}, got {type(a).__name__}"
            for j, (aj, bj) in enumerate(zip(a, b)):
                if bj is None:
                    if aj is not None:
                        return False, f"call {i}[{j}]: expected None, got {type(aj).__name__}"
                elif not isinstance(aj, torch.Tensor):
                    return False, f"call {i}[{j}]: got {type(aj).__name__}, not a tensor"
                elif aj.shape != bj.shape or aj.dtype != bj.dtype:
                    return False, f"call {i}[{j}]: got {tuple(aj.shape)} {aj.dtype}, want {tuple(bj.shape)} {bj.dtype}"
            continue
        if not isinstance(a, torch.Tensor):
            return False, f"call {i}: candidate returned {type(a).__name__}, not a tensor"
        if a.shape != b.shape or a.dtype != b.dtype:
            return False, f"call {i}: got {tuple(a.shape)} {a.dtype}, want {tuple(b.shape)} {b.dtype}"
    return True, ""


def _prepare_dual_load_solution(problem_dir, dest_dir) -> pathlib.Path:
    """Materialize a verbatim copy of ``problem_dir/reference.py`` as a standalone candidate solution.

    Replicates Hiker ``prepare_baseline`` dual-load semantics (``reference.py`` loaded once as
    ``engine_reference`` and a second time as ``candidate_solution`` from ``kernel.py``) so
    unbound module-local globals surface immediately during capture smoke testing.
    """
    ref_src = pathlib.Path(problem_dir) / "reference.py"
    if not ref_src.is_file():
        raise FileNotFoundError(f"--check-dual-load requires {ref_src}")
    dest = pathlib.Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ref_src, dest / "kernel.py")
    sol_path = dest / "solution.json"
    sol_path.write_text(
        json.dumps(
            {
                "name": "dual_load_reference_check",
                "spec": {"entry_point": "kernel.py::run"},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return sol_path


def main(task, argv=None):
    p = argparse.ArgumentParser(description=f"Hiker evaluator for {getattr(task, 'NAME', 'task')}")
    p.add_argument("problem_dir")
    p.add_argument("--solution", default=None)
    p.add_argument(
        "--check-dual-load",
        action="store_true",
        help="Copy problem_dir/reference.py verbatim to a temp kernel.py + solution.json and run it as candidate_solution (replicates Hiker prepare_baseline dual-load semantics).",
    )
    p.add_argument("--config", default=None)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("-o", "--output", required=True)
    p.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort immediately after the first non-PASSED workload (also enabled via E2E_EVAL_FAIL_FAST=1; use for capture smoke tests, keep OFF for authoritative scoring).",
    )
    p.add_argument(
        "--max-workloads",
        type=int,
        default=None,
        help="Evaluate only the first N workloads (also via E2E_EVAL_MAX_WORKLOADS=N; for quick pre-freeze smoke checks).",
    )
    p.add_argument(
        "--profile-smoke",
        action="store_true",
        help="Profile reference.py top CUDA kernels on the first passing workload (also via E2E_EVAL_PROFILE_SMOKE=1) to detect silent fallbacks.",
    )
    # Internal flags used when coordinator spawns multi-GPU workers
    p.add_argument("--_worker-rank", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--_world-size", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--_master-port", type=int, default=None, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if not a.solution and not a.check_dual_load:
        p.error("one of --solution or --check-dual-load is required")
    config = json.loads(pathlib.Path(a.config).read_text()) if a.config else {}
    if a.check_dual_load and a._worker_rank is None:
        with tempfile.TemporaryDirectory(prefix="e2e-dual-load-") as tmp:
            sol_path = _prepare_dual_load_solution(a.problem_dir, tmp)
            return evaluate(
                task, a.problem_dir, str(sol_path), config, a.output, a.timeout,
                rank=a._worker_rank, world_size=a._world_size, master_port=a._master_port,
                config_path=a.config, fail_fast=a.fail_fast, max_workloads=a.max_workloads,
                profile_smoke=a.profile_smoke,
            )
    return evaluate(
        task, a.problem_dir, a.solution, config, a.output, a.timeout,
        rank=a._worker_rank, world_size=a._world_size, master_port=a._master_port,
        config_path=a.config, fail_fast=a.fail_fast, max_workloads=a.max_workloads,
        profile_smoke=a.profile_smoke,
    )
