from __future__ import annotations

import hashlib
import itertools
import json
import re
from pathlib import Path


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


DEFAULT_GATES = {
    "min_speedup": 1.01,
    "max_case_regression": 0.03,
    "max_quality_drop": 0.0,
    "max_error_rate": 0.0,
    "max_fallback_rate": 0.0,
    "max_cv": 0.05,
    # Dispersion estimator for repetition stability: "pstdev" (default) or "mad" (robust to outliers).
    "cv_method": "pstdev",
    # Optional multiplier >= 1.0: when set, effective case CV limit = max(max_cv, factor * baseline_cv)
    # so heterogeneous workloads whose unmodified baseline exceeds static max_cv are not false-rejected.
    "adaptive_cv_factor": None,
    "max_peak_memory_gb": None,
    # Optional steady-pressure gates: cap preemption count and late/early throughput collapse ratio.
    "max_preemptions": None,
    "min_throughput_stability": None,
    "max_tpot_regression": 0.03,
    "max_ttft_regression": 0.05,
    "max_case_tail_regression": 0.15,
    # A case whose timed prompts were served this much from a prefix cache measured the cache.
    "max_cache_hit_rate": 0.05,
    # Cached tokens per request that every prompt legitimately shares (the chat template's
    # system message and opening); only cached tokens beyond it count toward max_cache_hit_rate.
    "allowed_prefix_tokens": 0,
    # The metric speedup and the case regression gate read: throughput, tpot (lower is
    # better) or round_ms (decode wall / verify calls; speculative-decoding suites).
    "speed_metric": "throughput",
    # |median candidate accept length / median baseline - 1| allowed per case; set it from an A/A.
    "max_accept_len_shift": None,
    "max_accuracy_drop_pp": None,
    # Correctness discipline: "strict" (default) or "semantic" (no bit-exact requirement; final
    # correctness is governed by end-to-end test-case semantic quality_passed).
    "correctness_mode": "strict",
    # Contract validation discipline: "strict" (full schema checks on intermediate stages) or
    # "flexible" (enforce only trust boundaries: git clean, commit match, frozen verifier & E2E).
    "contract_mode": "strict",
    # When true, the baseline stage must include a passing baseline_smoke receipt proving
    # the unmodified baseline passes frozen parity/verifier contracts before tuning begins.
    "require_baseline_smoke": False,
    # Layer cells mount all passing upstream block results and receive fixed starting-point
    # guidance in ADDITIONAL.md / round.md; set true only if you additionally want an explicit
    # inherited_seeds.json audit receipt gate.
    "require_layer_seed_inheritance": False,
    # Phase 3 capture fidelity gates:
    # - baseline_parity_bounds: allowed [min_ratio, max_ratio] between offline baseline_table
    #   latency and serving_profile_ms (when recorded in baseline_table.json).
    # - forbidden_reference_kernels: regexes forbidden in smoke.top_kernels (catches silent fallback).
    # - require_collective_parity: reject multi-GPU reference tasks whose smoke.top_kernels fall
    #   back to generic NCCL (ncclDevKernel_*) when live serving uses custom collectives or lacks
    #   live NCCL confirmation.
    # - require_multi_gpu_smoke_kernels: require non-empty smoke.top_kernels on non-simulated
    #   strict multi-GPU tasks (gpus > 1) so collectives & compute kernels are actually audited.
    # - min_block_e2e_gain: advisory Amdahl E2E speedup threshold after blocks finish (0.0 = off).
    "baseline_parity_bounds": [0.5, 2.0],
    "forbidden_reference_kernels": [],
    "require_collective_parity": True,
    "require_multi_gpu_smoke_kernels": True,
    "min_block_e2e_gain": 0.0,
    "repeats": 3,
}
SPEED_METRICS = ("throughput", "tpot", "round_ms")
CORRECTNESS_MODES = ("strict", "semantic")
CONTRACT_MODES = ("strict", "flexible")
WORKFLOWS = ("staged", "autonomous")
CV_METHODS = ("pstdev", "mad")
DEFAULT_STAGE_REVIEW = {
    "block": False,
    "layer": False,
    "serving_opt": False,
    "max_block_passes": 3,
    "max_layer_passes": 2,
    "max_serving_passes": 2,
    "min_headroom_pct": 1.0,
    # GPUs leased by review stages: 0 (offline/log audit), positive int, "inherit" (same as
    # reviewed block/layer), or "world_size" (full serving deployment for patch E2E probe).
    "gpus": 0,
    "profile_roofline": True,
    "e2e_probe": False,
    "audit_task_and_cases": True,
}
ROUND_TRACKS = ("kernel_layer", "serving_host", "compose")
DEFAULT_PHYSICAL_WALL = {
    "min_duty_cycle": 0.97,
    "max_compressible_solo_ms": 0.5,
}
# Gates that may be None: not configured, so not enforced and listed as such.
OPTIONAL_GATES = (
    "max_peak_memory_gb",
    "max_accept_len_shift",
    "max_accuracy_drop_pp",
    "adaptive_cv_factor",
    "max_preemptions",
    "min_throughput_stability",
)


def normalize_gates(gates):
    positive(gates["repeats"], "repeats")
    if gates.get("speed_metric", "throughput") not in SPEED_METRICS:
        raise ValueError(f"speed_metric must be one of {SPEED_METRICS}")
    if gates.get("correctness_mode", "strict") not in CORRECTNESS_MODES:
        raise ValueError(f"correctness_mode must be one of {CORRECTNESS_MODES}")
    if gates.get("contract_mode", "strict") not in CONTRACT_MODES:
        raise ValueError(f"contract_mode must be one of {CONTRACT_MODES}")
    if gates.get("cv_method", "pstdev") not in CV_METHODS:
        raise ValueError(f"cv_method must be one of {CV_METHODS}")
    if not isinstance(gates.get("require_baseline_smoke", False), bool):
        raise ValueError("require_baseline_smoke must be a boolean")
    if not isinstance(gates.get("require_layer_seed_inheritance", False), bool):
        raise ValueError("require_layer_seed_inheritance must be a boolean")
    if not isinstance(gates.get("require_collective_parity", True), bool):
        raise ValueError("require_collective_parity must be a boolean")
    if not isinstance(gates.get("require_multi_gpu_smoke_kernels", True), bool):
        raise ValueError("require_multi_gpu_smoke_kernels must be a boolean")
    bounds = gates.get("baseline_parity_bounds")
    if bounds is not None:
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in bounds)
            or float(bounds[0]) >= float(bounds[1])
        ):
            raise ValueError("gates.baseline_parity_bounds must be [low, high] with 0 < low < high")
    forb_k = gates.get("forbidden_reference_kernels", [])
    if not isinstance(forb_k, list) or not all(isinstance(p, str) and p for p in forb_k):
        raise ValueError("gates.forbidden_reference_kernels must be a list of non-empty regex strings")
    for pat in forb_k:
        re.compile(pat)
    min_bg = gates.get("min_block_e2e_gain", 0.0)
    if isinstance(min_bg, bool) or not isinstance(min_bg, (int, float)) or min_bg < 0:
        raise ValueError("gates.min_block_e2e_gain must be a non-negative number")
    for k, v in gates.items():
        if k in (
            "speed_metric",
            "correctness_mode",
            "contract_mode",
            "cv_method",
            "require_baseline_smoke",
            "require_layer_seed_inheritance",
            "baseline_parity_bounds",
            "forbidden_reference_kernels",
            "require_collective_parity",
            "require_multi_gpu_smoke_kernels",
        ) or (
            k in OPTIONAL_GATES and v is None
        ):
            continue
        if k in ("max_accept_len_shift", "max_cv") and isinstance(v, dict):
            if not v:
                raise ValueError(f"invalid gate {k}: per-case map cannot be empty")
            for case_key, lim in v.items():
                if (
                    not isinstance(case_key, str)
                    or not case_key.strip()
                    or isinstance(lim, bool)
                    or not isinstance(lim, (int, float))
                    or not 0 <= lim < float("inf")
                ):
                    raise ValueError(f"invalid gate {k}[{case_key!r}]")
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < float("inf"):
            raise ValueError(f"invalid gate {k}")
    if gates.get("adaptive_cv_factor") is not None and gates["adaptive_cv_factor"] < 1.0:
        raise ValueError("adaptive_cv_factor must be >= 1.0")
    if gates.get("min_throughput_stability") is not None and not (0.0 < gates["min_throughput_stability"] <= 1.0):
        raise ValueError("min_throughput_stability must be in (0, 1]")
    if type(gates.get("allowed_prefix_tokens", 0)) is not int:
        raise ValueError("allowed_prefix_tokens must be a non-negative integer")
    if gates["min_speedup"] < 1:
        raise ValueError("min_speedup must be >= 1")
    return gates


# Log lines of an agent CLI that the API refused before any work: auth, gateway, rate limit and
# usage-policy refusals.
GATEWAY_ERRORS = (
    r"(?i)\b(?:API|HTTP)\s*Error:?\s*(?:401|403|429|502|503|504)\b",
    r"(?i)failed to authenticate",
    r"(?i)usage policy",
    r"(?i)\b(?:status(?:[ _]code)?|code)\W{0,3}(?:401|403|429|502|503|504)\b",
    r"(?i)no available gemini accounts|no_schedulable_account",
)


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def load_config(path):
    cfg = read_json(path)
    root = Path(path).resolve().parent
    workflow = cfg.setdefault("workflow", "staged")
    if workflow not in WORKFLOWS:
        raise ValueError(f"workflow must be one of {WORKFLOWS}")
    cfg.setdefault("hardware", {"kind": "nvidia"})
    if workflow == "autonomous" and "optimizer" not in cfg:
        cfg["optimizer"] = {
            "repo": cfg["model"]["repo"],
            "kind": "generic",
            "platforms": [cfg["hardware"].get("name") or cfg["hardware"].get("kind", "nvidia")],
        }
    for key in ("model", "optimizer"):
        item = cfg[key]
        for field in ("repo",):
            p = Path(item[field]).expanduser()
            item[field] = str((root / p).resolve())
    bs = cfg["batch_sizes"]
    if isinstance(bs, dict):
        step = positive(bs.get("step", 1), "batch step")
        bs = list(
            range(
                positive(bs["min"], "batch min"),
                positive(bs["max"], "batch max") + 1,
                step,
            )
        )
    if not bs or len(set(bs)) != len(bs):
        raise ValueError("batch_sizes must be nonempty and unique")
    cfg["batch_sizes"] = sorted(positive(x, "batch size") for x in bs)
    cfg.setdefault("batch_scope", "global_requests")
    if cfg["batch_scope"] not in ("global_requests", "per_dp_rank"):
        raise ValueError("batch_scope must explicitly identify global/per-DP requests")
    ids = cfg["gpu_pool"]["ids"]
    if (
        not ids
        or any(not re.fullmatch(r"[A-Za-z0-9_-]+", str(i)) or isinstance(i, bool) for i in ids)
        or len(set(map(str, ids))) != len(ids)
    ):
        raise ValueError("gpu_pool.ids must be distinct device indices or path-safe device IDs")
    names = []
    for layout in cfg["parallel"]:
        name = layout["name"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError("parallel.name must be a path-safe identifier")
        names.append(name)
        world = positive(layout["world_size"], "world_size")
        if world > len(ids):
            raise ValueError(f"{name}: needs {world} GPUs, pool contains {len(ids)}")
        for dimension in ("tp", "dp", "ep", "dcp", "pp"):
            degree = positive(layout.get(dimension, 1), dimension)
            if world % degree:
                raise ValueError(f"{name}: {dimension} must divide world_size")
            layout[dimension] = degree
        # TP, attention-DP, EP and DCP can share ranks. Never multiply blindly.
        if not layout.get("rank_mapping"):
            raise ValueError(f"{name}: rank_mapping must explain overlapping groups")
        spec = layout.setdefault("speculation", "auto")
        if not isinstance(spec, str) or not spec:
            raise ValueError("speculation must name the deployment's draft algorithm, none or auto")
    if not names or len(set(names)) != len(names):
        raise ValueError("parallel names must be nonempty and unique")
    lengths = cfg.get("lengths")
    if not isinstance(lengths, list) or not lengths or len({v["name"] for v in lengths}) != len(lengths):
        raise ValueError("lengths is required: a nonempty list of uniquely named profiles")
    for v in lengths:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", v["name"]):
            raise ValueError("length profile name must be path-safe")
        if not v.get("distribution") or not v.get("input_tokens"):
            raise ValueError("length profile needs distribution and input_tokens")
        for n in v["input_tokens"]:
            positive(n, "input_tokens")
        positive(v["output_tokens"], "output_tokens")
    cfg["lengths"] = lengths
    if "matrix_cases" in cfg and cfg["matrix_cases"] is not None:
        raw_mc = cfg["matrix_cases"]
        if not isinstance(raw_mc, list) or not raw_mc:
            raise ValueError("matrix_cases must be a nonempty list when set")
        by_name = {v["name"]: v for v in lengths}
        seen_ids = set()
        norm_mc = []
        for item in raw_mc:
            if not isinstance(item, dict):
                raise ValueError("each matrix_cases entry must be an object")
            cid = item.get("id")
            if not isinstance(cid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", cid) or cid in seen_ids:
                raise ValueError(f"matrix_cases id must be unique and path-safe: {cid!r}")
            seen_ids.add(cid)
            bs_val = positive(item.get("batch_size"), f"matrix_cases[{cid}].batch_size")
            if bs_val not in cfg["batch_sizes"]:
                raise ValueError(f"matrix_cases[{cid}].batch_size {bs_val} not in batch_sizes")
            lname = item.get("length")
            if not isinstance(lname, str) or lname not in by_name:
                raise ValueError(f"matrix_cases[{cid}].length {lname!r} not in lengths")
            entry = {"id": cid, "batch_size": bs_val, "length": lname}
            if item.get("composition") is not None:
                comp = item["composition"]
                if not isinstance(comp, dict) or not comp:
                    raise ValueError(f"matrix_cases[{cid}].composition must be a nonempty dict")
                for b, cnt in comp.items():
                    if not isinstance(b, str) or not b:
                        raise ValueError(f"matrix_cases[{cid}].composition bucket must be nonempty string")
                    positive(cnt, f"matrix_cases[{cid}].composition.{b}")
                if sum(comp.values()) != bs_val:
                    raise ValueError(f"matrix_cases[{cid}].composition sum != batch_size {bs_val}")
                entry["composition"] = dict(comp)
            elif item.get("bucket") is not None:
                entry["bucket"] = str(item["bucket"])
            norm_mc.append(entry)
        cfg["matrix_cases"] = norm_mc
    budgets = cfg.setdefault("budget", {})
    for k, default in {
        "wall_seconds": 86400,
        "stage_seconds": 7200,
        "queue_seconds": 3600,
        "attempts": 5,
        "rounds": 2,
        "workers": 4,
    }.items():
        positive(budgets.setdefault(k, default), k)
    # Auth, gateway and usage-policy refusals mean the agent never reached the task: they back
    # off and retry without spending an attempt, up to gateway_retries times per job.
    positive(budgets.setdefault("gateway_retries", 6), "gateway_retries")
    backoff = budgets.setdefault("gateway_backoff_seconds", 60)
    if type(backoff) not in (int, float) or backoff <= 0:
        raise ValueError("gateway_backoff_seconds must be a positive number")
    # Bounded automatic rework of upstream integrate when `round` proves a correctness failure
    # on the frozen integrated commit (0 disables auto-rework).
    max_reworks = budgets.setdefault("max_integrate_reworks", 1)
    if isinstance(max_reworks, bool) or not isinstance(max_reworks, int) or max_reworks < 0:
        raise ValueError("budget.max_integrate_reworks must be a non-negative integer")
    # Soft wrap-up margin before hard stage timeout: controller writes request.wrap_up_signal
    # so running stages can finalize their last verified snapshot cleanly instead of being killed.
    wrap_up = budgets.setdefault("wrap_up_seconds", 900)
    if isinstance(wrap_up, bool) or not isinstance(wrap_up, (int, float)) or wrap_up < 0:
        raise ValueError("budget.wrap_up_seconds must be a non-negative number")
    default_policy = "autonomous" if workflow == "autonomous" else "fixed"
    policy = budgets.setdefault("round_policy", default_policy)
    if policy not in ("fixed", "autonomous"):
        raise ValueError("budget.round_policy must be 'fixed' or 'autonomous'")
    if policy == "autonomous":
        positive(budgets.setdefault("max_rounds", max(budgets["rounds"], 4)), "max_rounds")
        min_rs = budgets.setdefault("min_round_speedup", 1.01)
        if isinstance(min_rs, bool) or not isinstance(min_rs, (int, float)) or min_rs < 1.0:
            raise ValueError("budget.min_round_speedup must be >= 1.0")
        positive(budgets.setdefault("max_consecutive_rejects", 1), "max_consecutive_rejects")
    auto_full = budgets.setdefault("auto_full", False)
    if not isinstance(auto_full, bool):
        raise ValueError("budget.auto_full must be a boolean")
    rb = budgets.setdefault("round_baseline", "campaign")
    if rb not in ("campaign", "previous_winner"):
        raise ValueError("budget.round_baseline must be 'campaign' or 'previous_winner'")
    reprofile = budgets.setdefault("reprofile_between_rounds", False)
    if not isinstance(reprofile, bool):
        raise ValueError("budget.reprofile_between_rounds must be a boolean")
    serving_opt_enabled = budgets.setdefault("serving_opt_enabled", False)
    if not isinstance(serving_opt_enabled, bool):
        raise ValueError("budget.serving_opt_enabled must be a boolean")
    s_thresh = budgets.setdefault("serving_opt_threshold", 0.10)
    if isinstance(s_thresh, bool) or not isinstance(s_thresh, (int, float)) or not 0 <= s_thresh < 1:
        raise ValueError("budget.serving_opt_threshold must be a fraction in [0, 1)")
    par_tracks = budgets.setdefault("parallel_tracks", False)
    if not isinstance(par_tracks, bool):
        raise ValueError("budget.parallel_tracks must be a boolean")
    if par_tracks and not serving_opt_enabled:
        raise ValueError("budget.parallel_tracks requires budget.serving_opt_enabled=true")
    bft = budgets.setdefault("block_fast_track_e2e", False)
    if not isinstance(bft, bool):
        raise ValueError("budget.block_fast_track_e2e must be a boolean")
    bft_min = budgets.setdefault("block_fast_track_min_e2e_speedup", 1.03)
    if isinstance(bft_min, bool) or not isinstance(bft_min, (int, float)) or bft_min <= 1.0:
        raise ValueError("budget.block_fast_track_min_e2e_speedup must be > 1.0")
    pw_raw = budgets.get("physical_wall")
    if pw_raw is None:
        pw = dict(DEFAULT_PHYSICAL_WALL)
    elif isinstance(pw_raw, dict):
        unknown_pw = sorted(set(pw_raw) - set(DEFAULT_PHYSICAL_WALL))
        if unknown_pw:
            raise ValueError(f"budget.physical_wall has unknown keys: {unknown_pw}")
        pw = {**DEFAULT_PHYSICAL_WALL, **pw_raw}
    else:
        raise ValueError("budget.physical_wall must be a JSON object")
    if (
        isinstance(pw["min_duty_cycle"], bool)
        or not isinstance(pw["min_duty_cycle"], (int, float))
        or not 0.0 < pw["min_duty_cycle"] <= 1.0
    ):
        raise ValueError("budget.physical_wall.min_duty_cycle must be in (0, 1]")
    if (
        isinstance(pw["max_compressible_solo_ms"], bool)
        or not isinstance(pw["max_compressible_solo_ms"], (int, float))
        or pw["max_compressible_solo_ms"] < 0
    ):
        raise ValueError("budget.physical_wall.max_compressible_solo_ms must be a non-negative number")
    budgets["physical_wall"] = pw
    sr_raw = budgets.get("stage_review")
    if sr_raw is None:
        sr = dict(DEFAULT_STAGE_REVIEW)
    elif isinstance(sr_raw, dict):
        unknown = sorted(set(sr_raw) - set(DEFAULT_STAGE_REVIEW))
        if unknown:
            raise ValueError(f"budget.stage_review has unknown keys: {unknown}")
        sr = {**DEFAULT_STAGE_REVIEW, **sr_raw}
    else:
        raise ValueError("budget.stage_review must be a JSON object")
    for flag in ("block", "layer", "serving_opt", "profile_roofline", "e2e_probe", "audit_task_and_cases"):
        if not isinstance(sr[flag], bool):
            raise ValueError(f"budget.stage_review.{flag} must be a boolean")
    if sr["serving_opt"] and not serving_opt_enabled:
        raise ValueError("budget.stage_review.serving_opt requires budget.serving_opt_enabled=true")
    for cap in ("max_block_passes", "max_layer_passes", "max_serving_passes"):
        positive(sr[cap], f"stage_review.{cap}")
    min_hr = sr["min_headroom_pct"]
    if isinstance(min_hr, bool) or not isinstance(min_hr, (int, float)) or min_hr < 0:
        raise ValueError("budget.stage_review.min_headroom_pct must be a non-negative number")
    rev_gpus = sr["gpus"]
    if isinstance(rev_gpus, bool) or (
        isinstance(rev_gpus, int) and rev_gpus < 0
    ) or (
        not isinstance(rev_gpus, int) and rev_gpus not in ("inherit", "world_size")
    ):
        raise ValueError("budget.stage_review.gpus must be a non-negative int, 'inherit', or 'world_size'")
    budgets["stage_review"] = sr
    gate_defaults = dict(DEFAULT_GATES)
    if workflow == "autonomous":
        gate_defaults["contract_mode"] = "flexible"
    cfg["gates"] = normalize_gates({**gate_defaults, **cfg.get("gates", {})})
    if not isinstance(cfg.get("agent"), dict) or "argv" not in cfg["agent"]:
        raise ValueError("agent.argv is required: the site's own coding-agent command with {prompt}")
    argv = cfg["agent"]["argv"]
    if not argv or not all(isinstance(s, str) for s in argv):
        raise ValueError("agent.argv must be an argv list")
    if not any("{prompt}" in s or "{request}" in s for s in argv):
        raise ValueError("agent argv must accept {prompt} or {request}")
    models = cfg["agent"].setdefault("model_by_stage", {})
    commands = [argv, *cfg["agent"].get("stage_commands", {}).values()]
    takes_model = any("{agent_model}" in a for command in commands for a in command)
    if not isinstance(models, dict) or not all(isinstance(m, str) and m for m in models.values()):
        raise ValueError("agent.model_by_stage maps stage names (or default) to model ids")
    if models and not takes_model:
        raise ValueError("agent.model_by_stage is set but no agent command takes {agent_model}; "
                         "the model the request records would not be the one the agent runs")
    if takes_model and "default" not in models:
        raise ValueError("an agent command takes {agent_model}: agent.model_by_stage needs a default")
    patterns = cfg["agent"].setdefault("gateway_errors", list(GATEWAY_ERRORS))
    if not isinstance(patterns, list) or not all(isinstance(p, str) and p for p in patterns):
        raise ValueError("agent.gateway_errors must be a list of regular expressions")
    for pattern in patterns:
        re.compile(pattern)
    cfg["gpu_pool"].setdefault("reservation_dir", "/tmp/e2etool-reservations")
    # Point lock_dirs at the lock domain the site's other GPU jobs use; none by default.
    cfg["gpu_pool"].setdefault("lock_dirs", [])
    cfg["gpu_pool"].setdefault("groups", [ids])
    for group in cfg["gpu_pool"]["groups"]:
        if not group or not set(group) <= set(ids) or len(group) != len(set(group)):
            raise ValueError("GPU topology groups must be unique subsets of ids")
    if not any(
        len(g) >= max(p["world_size"] for p in cfg["parallel"]) for g in cfg["gpu_pool"]["groups"]
    ):
        raise ValueError("no topology group can hold the largest layout")
    from .blocks import normalize_blocks
    from .cell_campaign import result_collectors
    from .cell_driver import normalize_cell, stage_seconds
    from .skills import normalize_skills

    normalize_skills(cfg, root)
    normalize_blocks(cfg)
    normalize_cell(cfg, root, set(result_collectors(cfg["optimizer"])))
    if cfg["cell"].get("driver"):
        cells = stage_seconds(cfg, "block") + stage_seconds(cfg, "layer")
        req_rounds = 1 if cfg["budget"].get("round_policy") == "autonomous" else cfg["budget"]["rounds"]
        need = req_rounds * cells
        if cfg["budget"]["wall_seconds"] < need:
            raise ValueError(
                f"budget.wall_seconds {cfg['budget']['wall_seconds']} cannot hold "
                f"{req_rounds} round(s) of operator then layer cells ({need}s); "
                "raise wall_seconds or lower cell.driver.hours"
            )
    cfg.setdefault("hardware", {"kind": "nvidia"})
    from .extensions import get_hardware, get_optimizer

    get_optimizer(cfg["optimizer"]).check_platform(get_hardware(cfg["hardware"]))
    return cfg


def referenced_files(cfg):
    """{path: sha256} of every file the config reads by reference: @path values, DEVICE.md
    docs, and legacy AGENTS.md templates. The run's identity pins them so static hardware/runtime
    manuals cannot silently change mid-run (``cell.additional_doc`` is intentionally not pinned
    so operators can add dynamic tuning guidance across rounds)."""
    paths = set()

    def walk(value):
        if isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)
        elif isinstance(value, str) and value.startswith("@/"):
            paths.add(value[1:])

    walk(cfg)
    cell = cfg.get("cell") or {}
    for key in ("device_doc", "agents_template"):
        ref = cell.get(key)
        paths |= set(ref.values()) if isinstance(ref, dict) else {ref} if ref else set()
    return {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sorted(paths) if Path(p).is_file()}


def model_for(cfg, stage):
    models = cfg["agent"].get("model_by_stage", {})
    return models.get(stage, models.get("default"))


def matrix(cfg, layout):
    if cfg.get("matrix_cases"):
        by_name = {v["name"]: v for v in cfg["lengths"]}
        out = []
        for item in cfg["matrix_cases"]:
            row = {
                "id": item["id"],
                "batch_size": item["batch_size"],
                "batch_scope": cfg["batch_scope"],
                "length": by_name[item["length"]],
                "parallel": layout,
            }
            if "composition" in item:
                row["composition"] = dict(item["composition"])
            if "bucket" in item:
                row["bucket"] = item["bucket"]
            out.append(row)
        return out
    return [
        {
            "id": f"bs{bs}-{length['name']}",
            "batch_size": bs,
            "batch_scope": cfg["batch_scope"],
            "length": length,
            "parallel": layout,
        }
        for bs, length in itertools.product(cfg["batch_sizes"], cfg["lengths"])
    ]
