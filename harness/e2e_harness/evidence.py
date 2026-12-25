from __future__ import annotations

import hashlib
import math
import statistics
from pathlib import Path

from .blocks import (
    SHARE_TOLERANCE,
    composite_names,
    layer_key,
    validate_block_plan,
    validate_block_shares,
    validate_layer_plan,
    validate_layer_variant_shares,
)
from .cell_driver import CELL_STAGES
from .config import DEFAULT_GATES, ROUND_TRACKS, digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, name, minimum=0, strict=False):
    require(
        type(value) in (int, float) and math.isfinite(value),
        f"{name}: finite number required",
    )
    require(value > minimum if strict else value >= minimum, f"{name}: out of range")
    return value


def _coerce_skill_receipt(receipt):
    """Normalize a skill provenance receipt to {id: sha256}.

    Stage agents sometimes write a list of {"id", "sha256"} entries; accepting both keeps
    the provenance check exact while removing a pure formatting failure mode.
    """
    if isinstance(receipt, dict):
        return receipt
    if isinstance(receipt, list):
        out = {}
        for entry in receipt:
            require(
                isinstance(entry, dict) and entry.get("id") and entry.get("sha256"),
                "invalid skill receipt entry",
            )
            out[str(entry["id"])] = str(entry["sha256"])
        return out
    return receipt


def validate_capture_module(module):
    """Validate one captured module row (KV lengths optional for router/collective events)."""
    for key in ("phase", "name", "dtype", "kv_layout", "rank"):
        require(key in module, f"missing captured {key}")
    number(module["actual_m"], "actual M", strict=True)
    number(module["padded_m"], "padded M", module["actual_m"])
    kv_layout = str(module.get("kv_layout", "")).lower()
    kv_free = kv_layout in {"n/a", "na", "none", "no-kv", "router"}
    if kv_free and "kv_length_min" not in module and "kv_length_max" not in module:
        return
    require("kv_length_min" in module, "missing captured kv_length_min")
    require("kv_length_max" in module, "missing captured kv_length_max")
    number(module["kv_length_min"], "KV min")
    number(module["kv_length_max"], "KV max", module["kv_length_min"])


def _validate_block_task(contract, stage_name, contracts, request, base):
    from .task_contract import validate_task_contract

    require(
        len(contracts) == 1,
        f"{stage_name}: one frozen task per block/layer (one cell each), got {len(contracts)}",
    )
    if stage_name.startswith("block:"):
        require(
            contract.get("block_id") == stage_name.split(":", 1)[1],
            "task bound to wrong operator block",
        )
    validate_task_contract(contract, stage_name, request, base)
    driver = (request["config"].get("cell") or {}).get("driver") or {}
    for field in driver.get("contract_fields", []):
        require(
            isinstance(contract.get(field), str) and contract[field],
            f"{contract['task_id']}: {field} required by cell.driver.contract_fields",
        )
    if not request["simulate"]:
        from .cell_campaign import render

        values = {f"contract.{k}": v for k, v in contract.items() if isinstance(v, str)}
        for rel in driver.get("required_files", []):
            path = Path(request["optimizer_workspace"]) / render(rel, values)
            require(path.exists(), f"{contract['task_id']}: required file {path} was not registered")


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_sweep_line(sweep, label="step_breakdown.sweep_line"):
    """Validate optional multi-stream sweep-line exclusivity & device duty-cycle attribution."""
    require(isinstance(sweep, dict), f"{label} must be an object")
    duty = number(sweep.get("device_duty_cycle"), f"{label}.device_duty_cycle")
    require(duty <= 1.0, f"{label}.device_duty_cycle must be in [0, 1]")
    number(sweep.get("device_idle_ms"), f"{label}.device_idle_ms")
    number(sweep.get("non_dominant_solo_ms"), f"{label}.non_dominant_solo_ms")
    if sweep.get("kernels_per_step") is not None:
        number(sweep["kernels_per_step"], f"{label}.kernels_per_step", strict=True)
    top_ops = sweep.get("solo_top_ops")
    if top_ops is not None:
        require(isinstance(top_ops, list), f"{label}.solo_top_ops must be a list")
        for idx, op in enumerate(top_ops):
            require(isinstance(op, dict), f"{label}.solo_top_ops[{idx}] must be an object")
            require(
                isinstance(op.get("name"), str) and bool(op["name"].strip()),
                f"{label}.solo_top_ops[{idx}].name must be a non-empty string",
            )
            tot = number(op.get("total_ms"), f"{label}.solo_top_ops[{idx}].total_ms")
            solo = number(op.get("solo_ms"), f"{label}.solo_top_ops[{idx}].solo_ms")
            require(
                solo <= tot + 1e-6,
                f"{label}.solo_top_ops[{idx}].solo_ms ({solo}) cannot exceed total_ms ({tot})",
            )
            if op.get("overlap_pct") is not None:
                ov = number(op["overlap_pct"], f"{label}.solo_top_ops[{idx}].overlap_pct")
                require(ov <= 100.0 + 1e-6, f"{label}.solo_top_ops[{idx}].overlap_pct must be in [0, 100]")
    return sweep


def physical_wall_reached(breakdown, wall_cfg=None):
    """Determine from sweep-line attribution whether remaining non-dominant work is shadowed."""
    from .config import DEFAULT_PHYSICAL_WALL

    cfg = {**DEFAULT_PHYSICAL_WALL, **(wall_cfg or {})}
    sweep = (breakdown or {}).get("sweep_line") if isinstance(breakdown, dict) else None
    if not isinstance(sweep, dict):
        return {
            "reached": False,
            "duty_cycle": None,
            "non_dominant_solo_ms": None,
            "reason": "no sweep_line telemetry recorded",
        }
    duty = float(sweep["device_duty_cycle"])
    solo = float(sweep["non_dominant_solo_ms"])
    min_duty = float(cfg["min_duty_cycle"])
    max_solo = float(cfg["max_compressible_solo_ms"])
    reached = duty >= min_duty and solo <= max_solo
    return {
        "reached": reached,
        "duty_cycle": duty,
        "non_dominant_solo_ms": solo,
        "min_duty_cycle": min_duty,
        "max_compressible_solo_ms": max_solo,
        "reason": (
            f"device_duty_cycle={duty:.2%} >= {min_duty:.0%} and "
            f"non_dominant_solo_ms={solo:.3f} ms <= {max_solo:.3f} ms"
            if reached
            else f"headroom remains (duty_cycle={duty:.2%}, non_dominant_solo_ms={solo:.3f} ms)"
        ),
    }


def validate_step_breakdown(breakdown, label="step_breakdown"):
    """Validate a complete, self-consistent full-step attribution breakdown.

    Every millisecond of the profiled step must be accounted for across buckets so hidden
    out-of-layer work and host-dispatch idle bubbles cannot vanish between layers.
    """
    require(isinstance(breakdown, dict), f"{label} must be an object")
    require(
        isinstance(breakdown.get("basis"), str) and bool(breakdown["basis"].strip()),
        f"{label}.basis must describe the measurement instrument/denominator",
    )
    total = number(breakdown.get("total_step_ms"), f"{label}.total_step_ms", strict=True)
    buckets = breakdown.get("buckets")
    require(isinstance(buckets, dict) and bool(buckets), f"{label}.buckets must be a non-empty map")
    bucket_sum = 0.0
    for name, val in buckets.items():
        require(isinstance(name, str) and bool(name.strip()), f"{label}.buckets key must be non-empty string")
        bucket_sum += number(val, f"{label}.buckets.{name}")
    closure = abs(bucket_sum - total) / total
    require(
        closure <= SHARE_TOLERANCE,
        f"{label}: bucket sum {bucket_sum:.3f} ms does not close to total_step_ms {total:.3f} ms "
        f"(error {closure:.1%} > {SHARE_TOLERANCE:.0%})",
    )
    if breakdown.get("unprofiled_step_ms") is not None:
        number(breakdown["unprofiled_step_ms"], f"{label}.unprofiled_step_ms", strict=True)
    if breakdown.get("profiler_inflation") is not None:
        number(breakdown["profiler_inflation"], f"{label}.profiler_inflation", strict=True)
    ool = breakdown.get("out_of_layer_share")
    idle = breakdown.get("host_idle_share")
    if ool is not None:
        number(ool, f"{label}.out_of_layer_share")
        require(ool <= 1.0, f"{label}.out_of_layer_share must be in [0, 1]")
    if idle is not None:
        number(idle, f"{label}.host_idle_share")
        require(idle <= 1.0, f"{label}.host_idle_share must be in [0, 1]")
    if ool is not None and idle is not None:
        require(
            idle <= ool + 1e-6,
            f"{label}: host_idle_share ({idle:.4f}) cannot exceed out_of_layer_share ({ool:.4f})",
        )
    if breakdown.get("sweep_line") is not None:
        validate_sweep_line(breakdown["sweep_line"], f"{label}.sweep_line")
    return breakdown


def artifact_path(item, base):
    path = Path(item["path"])
    if not path.is_absolute():
        path = Path(base) / path
    path = path.resolve()
    require(path.is_file(), f"missing artifact {path}")
    require(file_hash(path) == item["sha256"], f"artifact changed: {path}")
    return path


def validate_baseline_smoke(smoke, label="baseline.baseline_smoke"):
    """Validate that an unmodified baseline passed every frozen verifier/parity contract."""
    require(isinstance(smoke, dict), f"{label} must be an object")
    require(smoke.get("passed") is True, f"{label}.passed must be true (baseline failed contract smoke)")
    checks = smoke.get("checks")
    require(isinstance(checks, list) and bool(checks), f"{label}.checks must list at least one smoke check")
    for idx, ch in enumerate(checks):
        require(isinstance(ch, dict), f"{label}.checks[{idx}] must be an object")
        require(
            isinstance(ch.get("name"), str) and bool(ch["name"].strip()),
            f"{label}.checks[{idx}].name must be a non-empty string",
        )
        require(
            ch.get("passed") is True,
            f"{label}.checks[{idx}] ({ch.get('name')}) failed on unmodified baseline: "
            f"{ch.get('detail', 'no detail')}",
        )
    return smoke


MATRIX_STAGES = ("capture", "round", "baseline", "e2e", "e2e_full")


def _check_integrate_collective_audit(result):
    """Reject integrated routes that explicitly report downgrading serving collectives to generic NCCL."""
    audits = []
    if isinstance(result.get("collective_audit"), dict):
        audits.append(("result", result["collective_audit"]))
    for idx, route in enumerate(result.get("routes") or []):
        if isinstance(route, dict) and isinstance(route.get("collective_audit"), dict):
            audits.append((route.get("name") or f"routes[{idx}]", route["collective_audit"]))
    for label, audit in audits:
        require(
            audit.get("downgraded_to_generic_nccl") is not True,
            f"integrate {label}: collective_audit reports downgraded_to_generic_nccl=true; "
            "bind the serving engine's native fast collective instead of generic dist.all_reduce/all_to_all_single",
        )
        require(
            audit.get("passed") is not False,
            f"integrate {label}: collective_audit.passed is false ({audit.get('reason', 'collective parity failed')})",
        )


def _validate_commit_stage(result, stage):
    """Shared trust-boundary check for any stage that produces a runnable committed candidate."""
    require(result.get("correctness_passed") is True, f"{stage} correctness failed")
    require(
        isinstance(result.get("candidate_commit"), str) and bool(result["candidate_commit"].strip()),
        f"{stage} must commit its changes",
    )
    for name in ("launch_argv", "rollback_argv"):
        require(
            isinstance(result.get(name), list)
            and result[name]
            and all(isinstance(x, str) for x in result[name]),
            f"missing runnable {name}",
        )


def _contract_mode(request):
    return (
        (request.get("config", {}).get("gates") or {}).get("contract_mode")
        or ("flexible" if (request.get("config") or {}).get("workflow") == "autonomous" else "strict")
    )


def required_block_seeds(request):
    """Return all passing upstream block.* seeds supplied to a layer/route request."""
    out = []
    for seed in request.get("seeds") or []:
        if not isinstance(seed, dict):
            continue
        source = str(seed.get("source") or "")
        name = str(seed.get("name") or "")
        if ".block." in source or name.startswith("block-"):
            out.append(seed)
    return out


def validate_layer_seed_inheritance(result, request):
    """Optionally enforce an explicit inherited_seeds.json receipt when opted in via
    ``gates.require_layer_seed_inheritance=true``."""
    if request.get("stage") != "layer":
        return
    gates = (request.get("config") or {}).get("gates") or {}
    if not gates.get("require_layer_seed_inheritance", False):
        return
    block_seeds = required_block_seeds(request)
    if not block_seeds:
        return
    inherited = result.get("inherited_seeds")
    require(
        isinstance(inherited, list) and bool(inherited),
        "layer stage with passing upstream block.* seeds MUST record non-empty inherited_seeds "
        "accounting for every passing block winner (gates.require_layer_seed_inheritance=true); "
        f"required block seeds: {[s['name'] for s in block_seeds]}",
    )
    by_source = {}
    for idx, entry in enumerate(inherited):
        require(isinstance(entry, dict), f"layer.inherited_seeds[{idx}] must be an object")
        for req_key in ("name", "source", "submission_id"):
            require(
                isinstance(entry.get(req_key), str) and bool(entry[req_key].strip()),
                f"layer.inherited_seeds[{idx}].{req_key} must be non-empty text",
            )
        status = entry.get("status")
        require(
            status in ("inherited", "superseded", "rejected"),
            f"layer.inherited_seeds[{idx}].status must be 'inherited', 'superseded', or 'rejected'",
        )
        if status in ("superseded", "rejected"):
            require(
                isinstance(entry.get("reason"), str) and bool(entry["reason"].strip()),
                f"layer.inherited_seeds[{idx}] with status={status!r} requires a non-empty reason",
            )
        src = entry["source"]
        require(src not in by_source, f"duplicate layer.inherited_seeds entry for source {src!r}")
        by_source[src] = entry

    missing = []
    for seed in block_seeds:
        src = seed["source"]
        if src not in by_source:
            missing.append(f"{seed['name']} ({src}, submission={seed.get('submission_id')})")
            continue
        entry = by_source[src]
        require(
            entry["name"] == seed["name"],
            f"layer.inherited_seeds[{src!r}].name {entry['name']!r} != expected {seed['name']!r}",
        )
        require(
            entry["submission_id"] == seed["submission_id"],
            f"layer.inherited_seeds[{src!r}].submission_id {entry['submission_id']!r} "
            f"!= judged block winner {seed['submission_id']!r}",
        )
    require(
        not missing,
        "layer stage dropped passing upstream block.* winner(s) instead of inheriting them: "
        + ", ".join(missing),
    )


def validate_result(result, request, base):
    for key in ("run_id", "job_id", "attempt_id", "config_id"):
        require(result.get(key) == request[key], f"stale/wrong result: {key}")
    require(result.get("status") == "ok", result.get("reason", "stage did not succeed"))
    require(
        result.get("simulated") is request["simulate"],
        "simulation/real evidence mismatch",
    )
    require(result.get("artifacts"), "every stage must retain raw evidence")
    for a in result["artifacts"]:
        artifact_path(a, base)
    if request.get("skills", {}).get("entries"):
        expected_skills = {e["id"]: e["sha256"] for e in request["skills"]["entries"]}
        receipt = _coerce_skill_receipt(result.get("skill_receipt")) or {}
        # Ids alone hide this failure: the ids match while the digests differ, so naming both
        # sides is the only way the agent can see which digest it got wrong.
        differ = "; ".join(
            f"{i}: expected {str(expected_skills.get(i))[:12]} got {str(receipt.get(i))[:12]}"
            for i in sorted({*expected_skills, *receipt})
            if expected_skills.get(i) != receipt.get(i)
        )
        require(receipt == expected_skills, f"missing/mismatched skill provenance receipt: {differ}")
    stage = request["stage"]
    flexible = _contract_mode(request) == "flexible"
    matrix_rows = request.get("matrix")
    if stage in MATRIX_STAGES:
        require(isinstance(matrix_rows, list) and bool(matrix_rows), f"{stage} request requires non-empty matrix")
        expected = {x["id"] for x in matrix_rows}
    else:
        expected = {x["id"] for x in (matrix_rows or [])}
    if stage == "discover":
        caps = result["capabilities"]
        validate_block_plan(result.get("block_plan"), request)
        layer_plan = result.get("layer_plan")
        if layer_plan is not None:
            validate_layer_plan(layer_plan, result.get("block_plan"), request)
        names = list(composite_names(request["parallel"]))
        accepted_key_sets = [set(names)]
        if (
            layer_plan is not None
            and len(layer_plan.get("variants") or []) >= 2
            and not (request["parallel"].get("layer_variants") or [])
        ):
            variant_caps = {layer_key(v["id"]) for v in layer_plan["variants"]} | {
                r["id"] for r in request["parallel"].get("routes", [])
            }
            accepted_key_sets.append(variant_caps)
        require(
            set(caps) in accepted_key_sets,
            "capabilities must be the layer (or discovered layer_plan variants) and the declared routes",
        )
        for name, cap in caps.items():
            require(
                type(cap["supported"]) is bool and cap.get("reason"),
                "invalid capability proof",
            )
            require(cap.get("source_refs"), f"capability {name} lacks source references")
            if cap["supported"]:
                require(
                    type(cap["gpus"]) is int
                    and 0 < cap["gpus"] <= request["parallel"]["world_size"],
                    "invalid runtime GPU requirement",
                )
                require(cap.get("task_ids"), f"{name}: missing task IDs")
        speculation = result["speculation"]
        # Which draft algorithm runs is a deployment fact; its routes are declared per layout.
        require(isinstance(speculation, str) and speculation, "must resolve auto speculation")
        require(
            request["parallel"]["speculation"] in ("auto", speculation),
            "requested speculation unsupported",
        )
        require(
            result.get("deployment_contract"),
            "missing model/runtime/weights/quality contract",
        )
    elif stage == "capture":
        rows = result["captures"]
        require(
            {r["case_id"] for r in rows} == expected,
            "capture does not cover the requested matrix",
        )
        require(len(rows) == len(expected), "duplicate captures")
        for row in rows:
            require(row.get("modules"), "capture needs actual per-module rows")
            for module in row["modules"]:
                validate_capture_module(module)
        tuned = [
            key.split(":", 1)[1]
            for key, cap in request["capabilities"].items()
            if key.startswith("block:") and cap["supported"]
        ]
        for row in rows:
            seen = {m.get("block_id") for m in row["modules"]}
            missing = [b for b in tuned if b not in seen]
            require(not missing, f"dump has no rows of blocks {missing} in {row['case_id']}")
        expected_contracts = {k for k, cap in request["capabilities"].items() if cap["supported"]}
        require(
            set(result["task_contracts"]) == expected_contracts,
            "task contracts do not match the tuned blocks and composites",
        )
        for stage_name, contracts in result["task_contracts"].items():
            require(
                stage_name in request["capabilities"] and contracts, "invalid task contract stage"
            )
            coverage = set()
            for c in contracts:
                require(
                    c.get("task_id") and c.get("benchmarks_sha") and c.get("precision_contract"),
                    "missing immutable task/benchmark/precision contract",
                )
                require(
                    c.get("workload_ids") and len(c["workload_ids"]) == len(set(c["workload_ids"])),
                    "empty or duplicated judge workload IDs",
                )
                _validate_block_task(c, stage_name, contracts, request, base)
                covered = set(c["coverage_case_ids"])
                require(covered and covered <= expected, "invalid task case coverage")
                coverage.update(covered)
            require(coverage == expected, "task stage omits requested BS/length cases")
        archetypes = (request.get("parallel") or {}).get("layer_archetypes") or []
        if archetypes:
            required_arch = {a["id"] for a in archetypes}
            seen_arch = set(result.get("archetype_coverage") or [])
            for row in rows:
                for m in row.get("modules", []):
                    if m.get("layer_archetype"):
                        seen_arch.add(m["layer_archetype"])
            for contracts in result["task_contracts"].values():
                for c in contracts:
                    seen_arch.update(c.get("archetype_coverage") or [])
            missing_arch = sorted(required_arch - seen_arch)
            require(
                not missing_arch,
                f"capture misses declared layer_archetypes {missing_arch}; "
                "stratified capture must cover every layer archetype",
            )
    elif stage in CELL_STAGES:
        from .extensions import get_optimizer

        cell_skills = {
            e["id"]: e["sha256"]
            for e in request.get("skills", {}).get("entries", [])
            if e["scope"] == "cell"
        }
        generic = (request.get("config", {}).get("optimizer", {}).get("kind") == "generic")
        if cell_skills and not generic:
            from .config import read_json

            receipts = result.get("cell_skill_receipts", [])
            require(
                len(receipts) == len(request["task_contracts"])
                and {r["task_id"] for r in receipts}
                == {c["task_id"] for c in request["task_contracts"]},
                "missing per-task cell skill delivery receipts",
            )
            for receipt in receipts:
                data = read_json(artifact_path(receipt["manifest"], base))
                entries = data["entries"]
                require(
                    len(entries) == len(cell_skills)
                    and {e["id"]: e["sha256"] for e in entries} == cell_skills,
                    "cell skills differ from requested bundles",
                )
                require(
                    all(Path(e["path"]).is_absolute() for e in entries),
                    "cell skill paths must be absolute",
                )
                require(
                    data["sha256"] == request["skills"]["sha256"],
                    "cell skill manifest identity differs",
                )
        get_optimizer(request["config"]["optimizer"]).validate(result, request, base)
        validate_layer_seed_inheritance(result, request)
    elif stage == "reprofile":
        validate_step_breakdown(result.get("step_breakdown"), "reprofile.step_breakdown")
        validate_block_shares(result.get("block_shares"), request["block_plan"])
        require(result.get("share_evidence"), "reprofile must retain its share/timeline evidence")
        artifact_path(result["share_evidence"], base)
        lvs = result.get("layer_variant_shares")
        if lvs is not None:
            require(isinstance(lvs, dict), "reprofile.layer_variant_shares must be an object")
            for vid, share in lvs.items():
                require(isinstance(vid, str) and bool(vid.strip()), "invalid layer variant id in shares")
                val = number(share, f"reprofile.layer_variant_shares.{vid}")
                require(val <= 1.0, f"reprofile.layer_variant_shares.{vid} must be in [0, 1]")
    elif stage == "optimize":
        # Autonomous free-form optimization round: enforce only the trust boundary
        # (either an explicit convergence stop with no_changes, or a clean runnable commit).
        summary = result.get("summary") or result.get("reason")
        require(isinstance(summary, str) and bool(summary.strip()), "optimize must include non-empty summary")
        if result.get("stop") is not None:
            require(isinstance(result["stop"], bool), "optimize.stop must be a boolean")
        if result.get("no_changes") is not None:
            require(isinstance(result["no_changes"], bool), "optimize.no_changes must be a boolean")
        if not (result.get("stop") is True and result.get("no_changes") is True):
            _validate_commit_stage(result, "optimize")
        if result.get("step_breakdown") is not None:
            validate_step_breakdown(result["step_breakdown"], "optimize.step_breakdown")
    elif stage == "serving_opt":
        _validate_commit_stage(result, "serving_opt")
        if not flexible or result.get("changes") is not None:
            changes = result.get("changes")
            require(
                isinstance(changes, list) and bool(changes),
                "serving_opt.changes must list every guarded host/runtime optimization",
            )
            if not flexible:
                for idx, ch in enumerate(changes):
                    require(isinstance(ch, dict), f"serving_opt.changes[{idx}] must be an object")
                    for req_key in ("name", "guard", "mechanism"):
                        require(
                            isinstance(ch.get(req_key), str) and bool(ch[req_key].strip()),
                            f"serving_opt.changes[{idx}].{req_key} must be non-empty text",
                        )
        ab = result.get("serving_ab")
        if not flexible or ab is not None:
            require(isinstance(ab, dict), "serving_opt.serving_ab matched in-session A/B receipt required")
            require(ab.get("order") in ("ABBA", "BAAB"), "serving_opt.serving_ab.order must be ABBA or BAAB")
            require(ab.get("sanity_passed") is True, "serving_opt.serving_ab.sanity_passed must be true")
            base_ms = number(ab.get("baseline_median_ms"), "serving_ab.baseline_median_ms", strict=True)
            cand_ms = number(ab.get("candidate_median_ms"), "serving_ab.candidate_median_ms", strict=True)
            if ab.get("speedup") is not None:
                spd = number(ab["speedup"], "serving_ab.speedup", strict=True)
                require(
                    math.isclose(spd, base_ms / cand_ms, rel_tol=1e-2),
                    "serving_ab.speedup must equal baseline_median_ms / candidate_median_ms",
                )
        for bk in ("step_breakdown_before", "step_breakdown_after"):
            if result.get(bk) is not None:
                validate_step_breakdown(result[bk], f"serving_opt.{bk}")
    elif stage == "compose":
        _validate_commit_stage(result, "compose")
        sources = result.get("composed_sources")
        if not flexible or sources is not None:
            require(
                isinstance(sources, list) and bool(sources),
                "compose.composed_sources must list every merged branch/track",
            )
            for idx, src in enumerate(sources):
                require(isinstance(src, dict), f"compose.composed_sources[{idx}] must be an object")
                for req_key in ("name", "ref"):
                    require(
                        isinstance(src.get(req_key), str) and bool(src[req_key].strip()),
                        f"compose.composed_sources[{idx}].{req_key} must be non-empty string",
                    )
        hooks = result.get("hook_audit")
        if not flexible or hooks is not None:
            require(
                isinstance(hooks, list) and bool(hooks),
                "compose.hook_audit must audit every runtime hook interaction point",
            )
            for idx, hk in enumerate(hooks):
                require(isinstance(hk, dict), f"compose.hook_audit[{idx}] must be an object")
                require(
                    isinstance(hk.get("hook_point"), str) and bool(hk["hook_point"].strip()),
                    f"compose.hook_audit[{idx}].hook_point must be non-empty string",
                )
                owners = hk.get("owners")
                require(
                    isinstance(owners, list)
                    and bool(owners)
                    and all(isinstance(o, str) and bool(o.strip()) for o in owners),
                    f"compose.hook_audit[{idx}].owners must list non-empty owner names",
                )
                require(
                    hk.get("chaining_verified") is True,
                    f"compose.hook_audit[{idx}] ({hk.get('hook_point')}) chaining_verified must be true",
                )
        # Active dispatch coverage is a real trust boundary: always enforced.
        cov = result.get("coverage")
        require(isinstance(cov, dict), "compose.coverage {route_hits, fallback_rate} is required")
        hits = cov.get("route_hits")
        if isinstance(hits, dict):
            hits_total = sum(v for v in hits.values() if isinstance(v, (int, float)) and not isinstance(v, bool))
        else:
            hits_total = hits
        number(hits_total, "compose.coverage.route_hits", strict=True)
        fb = number(cov.get("fallback_rate"), "compose.coverage.fallback_rate")
        require(fb <= 1.0, "compose.coverage.fallback_rate must be in [0, 1]")
        max_fb = (request.get("config", {}).get("gates") or {}).get("max_fallback_rate")
        if max_fb is not None:
            require(
                fb <= max_fb,
                f"compose.coverage.fallback_rate {fb:.4f} exceeds max_fallback_rate ({max_fb:.4f})",
            )
    elif stage == "integrate":
        _validate_commit_stage(result, "integrate")
        if not flexible or result.get("routes") is not None:
            require(
                result.get("routes"),
                "integration must record enabled routes and fallback predicates",
            )
        if ((request.get("config") or {}).get("gates") or {}).get("require_collective_parity", True):
            _check_integrate_collective_audit(result)
    elif stage == "round":
        require(
            result.get("correctness_passed") is True,
            "complete-round state correctness failed",
        )
        require(
            {r["case_id"] for r in result["rounds"]} == expected,
            "round matrix incomplete",
        )
        for r in result["rounds"]:
            for key in (
                "verify_ms",
                "draft_ms",
                "accept_ms",
                "state_commit_ms",
                "accepted_tokens",
            ):
                number(r[key], key)
            number(r["round_ms"], "round_ms", strict=True)
            require(r["accepted_tokens"] > 0, "round must produce actual accepted tokens")
    elif stage == "review":
        decision = result.get("decision")
        require(decision in ("continue", "proceed"), "review.decision must be 'continue' or 'proceed'")
        reason = result.get("reason")
        require(isinstance(reason, str) and bool(reason.strip()), "review.reason must be non-empty text")
        if result.get("estimated_headroom_pct") is not None:
            number(result["estimated_headroom_pct"], "estimated_headroom_pct")
        focus = result.get("next_focus")
        if decision == "continue":
            require(
                isinstance(focus, list)
                and bool(focus)
                and all(isinstance(item, str) and bool(item.strip()) for item in focus),
                "review.next_focus must list concrete targets when decision is 'continue'",
            )
        elif focus is not None:
            require(
                isinstance(focus, list) and all(isinstance(item, str) for item in focus),
                "review.next_focus must be a list of strings",
            )
        avoid = result.get("avoid")
        if avoid is not None:
            require(
                isinstance(avoid, list) and all(isinstance(item, str) for item in avoid),
                "review.avoid must be a list of strings",
            )
        rctx = request.get("review_context") or {}
        roof = result.get("roofline_analysis")
        if roof is not None:
            require(
                isinstance(roof, dict)
                and isinstance(roof.get("summary"), str)
                and bool(roof["summary"].strip()),
                "review.roofline_analysis must be an object with non-empty summary",
            )
            if roof.get("utilization_pct") is not None:
                number(roof["utilization_pct"], "roofline_analysis.utilization_pct")
        probe = result.get("e2e_probe")
        if rctx.get("e2e_probe"):
            require(isinstance(probe, dict), "review.e2e_probe is required when stage_review.e2e_probe=true")
        if probe is not None:
            require(isinstance(probe, dict), "review.e2e_probe must be an object")
            require(isinstance(probe.get("ran"), bool), "review.e2e_probe.ran must be a boolean")
            require(isinstance(probe.get("passed"), bool), "review.e2e_probe.passed must be a boolean")
            if rctx.get("e2e_probe"):
                require(probe["ran"] is True, "review.e2e_probe.ran must be true when e2e_probe is enabled")
            if probe.get("semantic_passed") is not None:
                require(
                    isinstance(probe["semantic_passed"], bool),
                    "review.e2e_probe.semantic_passed must be a boolean",
                )
            if probe.get("speedup") is not None:
                number(probe["speedup"], "e2e_probe.speedup")
        audit = result.get("task_audit")
        if audit is not None:
            require(isinstance(audit, dict), "review.task_audit must be an object")
            require(
                isinstance(audit.get("task_definition_valid"), bool)
                and isinstance(audit.get("test_cases_valid"), bool),
                "review.task_audit must include boolean task_definition_valid and test_cases_valid",
            )
            for list_key in ("issues", "recommendations"):
                val = audit.get(list_key)
                require(
                    isinstance(val, list) and all(isinstance(x, str) for x in val),
                    f"review.task_audit.{list_key} must be a list of strings",
                )
    elif stage == "decide":
        decision = result.get("decision")
        require(decision in ("continue", "stop"), "decide.decision must be 'continue' or 'stop'")
        reason = result.get("reason")
        require(isinstance(reason, str) and bool(reason.strip()), "decide.reason must be non-empty text")
        if result.get("estimated_headroom_pct") is not None:
            number(result["estimated_headroom_pct"], "estimated_headroom_pct")
        focus = result.get("next_focus")
        if decision == "continue":
            require(
                isinstance(focus, list)
                and bool(focus)
                and all(isinstance(item, str) and bool(item.strip()) for item in focus),
                "decide.next_focus must list concrete targets when decision is 'continue'",
            )
        elif focus is not None:
            require(
                isinstance(focus, list) and all(isinstance(item, str) for item in focus),
                "decide.next_focus must be a list of strings",
            )
        if result.get("next_track") is not None:
            require(
                result["next_track"] in ROUND_TRACKS,
                f"decide.next_track must be one of {ROUND_TRACKS}",
            )
            serving_opt_enabled = bool(
                ((request.get("config") or {}).get("budget") or {}).get("serving_opt_enabled", False)
            )
            require(
                result["next_track"] != "serving_host" or serving_opt_enabled,
                "decide.next_track='serving_host' requires budget.serving_opt_enabled=true "
                "(framework-level serving_opt is disabled by default)",
            )
        if result.get("re_capture") is not None:
            require(isinstance(result["re_capture"], bool), "decide.re_capture must be a boolean")
        for list_key in ("focus_blocks", "focus_layer_variants", "avoid"):
            if result.get(list_key) is not None:
                val = result[list_key]
                require(
                    isinstance(val, list) and all(isinstance(x, str) and bool(x.strip()) for x in val),
                    f"decide.{list_key} must be a list of non-empty strings",
                )
        dctx = request.get("decision_context") or {}
        wall = dctx.get("physical_wall_status") or {}
        if not flexible and decision == "continue" and wall.get("reached") is True:
            override = result.get("wall_override_reason")
            require(
                isinstance(override, str) and bool(override.strip()),
                "decide.wall_override_reason is required to continue after sweep-line physical wall is reached",
            )
    elif stage in ("baseline", "e2e", "e2e_full"):
        if stage == "baseline":
            if request.get("block_plan") is not None:
                validate_block_shares(result.get("block_shares"), request["block_plan"])
                require(result.get("share_evidence"), "baseline must retain its share profile")
                artifact_path(result["share_evidence"], base)
            elif result.get("share_evidence") is not None:
                artifact_path(result["share_evidence"], base)
            layer_plan = request.get("layer_plan")
            static_lv = (request.get("parallel") or {}).get("layer_variants") or []
            if (
                isinstance(layer_plan, dict)
                and len(layer_plan.get("variants") or []) >= 2
                and not static_lv
            ):
                validate_layer_variant_shares(result.get("layer_variant_shares"), layer_plan)
            elif result.get("layer_variant_shares") is not None and isinstance(layer_plan, dict):
                validate_layer_variant_shares(result.get("layer_variant_shares"), layer_plan)
            if result.get("step_breakdown") is not None:
                validate_step_breakdown(result["step_breakdown"], "baseline.step_breakdown")
            req_smoke = bool((request.get("config", {}).get("gates") or {}).get("require_baseline_smoke"))
            if req_smoke or result.get("baseline_smoke") is not None:
                validate_baseline_smoke(result.get("baseline_smoke"), "baseline.baseline_smoke")
        if "acceptance" in result:
            acceptance = result["acceptance"]
            require(
                isinstance(acceptance, dict)
                and isinstance(acceptance.get("suite"), str)
                and type(acceptance.get("final")) is bool,
                "acceptance must be {suite: str, final: bool}",
            )
        rows = result["measurements"]
        require(
            {r["case_id"] for r in rows} == expected and len(rows) == len(expected),
            "request benchmark matrix incomplete or duplicated",
        )
        for row in rows:
            require(
                row.get("comparison_id")
                == digest(
                    {
                        "case": next(c for c in request["matrix"] if c["id"] == row["case_id"]),
                        "deployment": request["deployment_contract"],
                    }
                ),
                "A/B comparison contract mismatch",
            )
            require(isinstance(row.get("quality_passed"), bool), "quality_passed: bool required")
            if stage == "baseline":
                require(row["quality_passed"], "baseline failed its own quality check")
            sample_sets = (
                ("baseline_samples", "candidate_samples") if stage in ("e2e", "e2e_full") else ("samples",)
            )
            for key in sample_sets:
                samples = row[key]
                require(
                    len(samples) >= request["config"]["gates"]["repeats"],
                    "not enough repeated measurements",
                )
                for sample in samples:
                    for metric in ("output_tokens", "elapsed_s", "throughput", "ttft_p99_ms", "tpot_p99_ms"):
                        number(
                            sample[metric],
                            metric,
                            strict=metric in ("elapsed_s", "throughput", "output_tokens"),
                        )
                    # null means not measured; compare lists the gates that therefore did not run.
                    for metric in CAP_METRICS + SPEC_METRICS + PRESSURE_METRICS:
                        if sample.get(metric) is not None:
                            number(sample[metric], metric)
                    require(
                        all(sample[k] is None or sample[k] <= 1 for k in ("error_rate", "fallback_rate")),
                        "rates must be normalized to [0,1]",
                    )
                    # Throughput is sampled on a request wave: accept either the per-request
                    # output token count or an explicit total_output_tokens for the wave.
                    token_count = sample.get("total_output_tokens", sample["output_tokens"])
                    require(
                        math.isclose(
                            sample["throughput"], token_count / sample["elapsed_s"], rel_tol=1e-4
                        )
                        or math.isclose(
                            sample["throughput"],
                            sample["output_tokens"] / sample["elapsed_s"],
                            rel_tol=1e-4,
                        ),
                        "throughput must use output tokens (per-request or total) / request wall time",
                    )
                    if key == "candidate_samples" and sample["route_hits"] is not None:
                        hits = sample["route_hits"]
                        if isinstance(hits, dict):
                            # route_hits may be a per-route map; the gate needs the total.
                            hits = sum(v for v in hits.values() if isinstance(v, (int, float)))
                        number(hits, "route_hits", strict=True)
            if stage in ("e2e", "e2e_full"):
                require(
                    row.get("order") in ("ABBA", "BAAB"),
                    "matched interleaved A/B required",
                )
                require(
                    len(row["baseline_samples"]) == len(row["candidate_samples"]),
                    "unpaired repeats",
                )
    return result


TAIL_GATES = (("ttft", "ttft_p99_ms", "max_ttft_regression"), ("tpot", "tpot_p99_ms", "max_tpot_regression"))
CAP_GATES = (
    ("error_rate", "max_error_rate"),
    ("fallback_rate", "max_fallback_rate"),
    ("peak_memory_gb", "max_peak_memory_gb"),
)
CAP_METRICS = tuple(metric for metric, _ in CAP_GATES)
# Steady-pressure diagnostics (optional per-sample fields; gated only when configured).
PRESSURE_METRICS = ("preemptions", "kv_usage_peak", "throughput_decay_ratio")


# speed_metric -> (sample key, lower is better)
SPEED_METRICS = {"throughput": ("throughput", False), "tpot": ("tpot_p99_ms", True), "round_ms": ("round_ms", True)}
# Speculative-decoding metrics, present when the server exposed its verify counter.
SPEC_METRICS = ("round_ms", "accept_len")


def _dispersion(values, method="pstdev"):
    """Relative spread of repeated measurements: standard CV or robust MAD/median."""
    if not values:
        return 0.0
    if method == "mad":
        med = statistics.median(values)
        if med == 0:
            return 0.0
        mad = statistics.median([abs(v - med) for v in values])
        return (1.4826 * mad) / abs(med)
    mean = statistics.mean(values)
    return 0.0 if mean == 0 else statistics.pstdev(values) / abs(mean)


def _sample_prompt_key(sample):
    reqs = sample.get("requests")
    if not isinstance(reqs, list) or not reqs:
        return None
    ids = []
    for req in reqs:
        if not isinstance(req, dict):
            return None
        rid = req.get("id")
        if not isinstance(rid, str) or not rid:
            return None
        ids.append(rid)
    return tuple(sorted(ids))


def _repetition_dispersion(samples, speed_key, method):
    """Dispersion across repeated measurements of the same workload.

    In ABBA runs with multiple waves per session, each wave may run a different
    prompt set (e.g. two distinct bs=1 prompts with different speculative accept
    lengths) that is repeated across A1/A2 and B1/B2. Pooling distinct prompt
    sets conflates inter-prompt heterogeneity with measurement instability.
    When every distinct prompt set in ``samples`` is repeated at least twice,
    report the worst-case (max) within-prompt-set dispersion so genuine
    instability on any prompt set is still caught while inter-prompt variance
    does not cause false CV rejections.
    """
    values = [s.get(speed_key) for s in samples]
    raw_cv = _dispersion(values, method)
    keys = [_sample_prompt_key(s) for s in samples]
    if None in keys:
        return raw_cv, raw_cv, "flat"
    groups = {}
    for key, val in zip(keys, values):
        groups.setdefault(key, []).append(val)
    if len(groups) < 2 or not all(len(vals) >= 2 for vals in groups.values()):
        return raw_cv, raw_cv, "flat"
    return max(_dispersion(vals, method) for vals in groups.values()), raw_cv, "within_prompt_set"


def _case_cv_limit(max_cv_gate, case_id):
    if isinstance(max_cv_gate, dict):
        return max_cv_gate.get(case_id, max_cv_gate.get("default"))
    return max_cv_gate


def _cached_beyond_prefix(sample, allowed):
    """Cached tokens of a wave beyond the per-request allowance. A wave without per-request rows
    counts as one request, which can only under-allow."""
    requests = sample.get("requests") or [sample]
    return sum(max(0, r["cached_tokens"] - allowed) for r in requests)


def _arm_medians(before, after, key):
    a, b = [s.get(key) for s in before], [s.get(key) for s in after]
    if not a or None in a + b:
        return None
    return {"baseline": statistics.median(a), "candidate": statistics.median(b),
            "ratio": _median_ratio(a, b)}


def _geomean(values):
    if any(v == math.inf for v in values):
        return math.inf
    if any(v == 0 for v in values):
        return 0.0
    return math.exp(statistics.mean(math.log(v) for v in values))


def _median_ratio(before, after):
    a, b = statistics.median(before), statistics.median(after)
    if a == 0:
        return 1.0 if b == 0 else math.inf
    return b / a


def compare(result, gates):
    # Run directories saved before a gate existed still resume with its default.
    gates = {**DEFAULT_GATES, **gates}
    rows = result["measurements"]
    reasons, ratios = [], []
    not_enforced = {}
    for metric, gate in CAP_GATES:
        if gates[gate] is None:
            not_enforced[gate] = "not configured"
        elif all(s.get(metric) is None for row in rows for s in row["candidate_samples"]):
            not_enforced[gate] = f"{metric} not measured"
    # Optional steady-pressure gates: only checked/reported when explicitly configured.
    if gates.get("max_preemptions") is not None:
        if all(s.get("preemptions") is None for row in rows for s in row["candidate_samples"]):
            not_enforced["max_preemptions"] = "preemptions not measured"
    if gates.get("min_throughput_stability") is not None:
        if all(s.get("throughput_decay_ratio") is None for row in rows for s in row["candidate_samples"]):
            not_enforced["min_throughput_stability"] = "throughput_decay_ratio not measured"
    cache_rates, raw_cache_rates = {}, {}
    for row in rows:
        samples = row["baseline_samples"] + row["candidate_samples"]
        cached = [s.get("cached_tokens") for s in samples]
        prompt = sum(s.get("prompt_tokens") or 0 for s in samples)
        if None not in cached and prompt:
            excess = sum(_cached_beyond_prefix(s, gates["allowed_prefix_tokens"]) for s in samples)
            cache_rates[row["case_id"]] = excess / prompt
            raw_cache_rates[row["case_id"]] = sum(cached) / prompt
    if not cache_rates:
        not_enforced["max_cache_hit_rate"] = "cached_tokens not reported"
    for case, rate in cache_rates.items():
        if rate > gates["max_cache_hit_rate"]:
            reasons.append(f"{case}: invalid, prefix cache served {rate:.1%} of prompt tokens beyond "
                           f"the {gates['allowed_prefix_tokens']}-token shared prefix (max_cache_hit_rate)")
    speed_key, lower_is_better = SPEED_METRICS[gates["speed_metric"]]
    cv_method = gates.get("cv_method", "pstdev")
    adaptive_factor = gates.get("adaptive_cv_factor")
    case_speedups, spec, case_stability = {}, {}, {}
    for row in rows:
        a, b = row["baseline_samples"], row["candidate_samples"]
        case = row["case_id"]
        if not row["quality_passed"]:
            reasons.append(f"{case}: quality verdict failed")
        for sample in b:
            for metric, gate in CAP_GATES:
                if gate not in not_enforced and sample.get(metric) is not None and sample[metric] > gates[gate]:
                    reasons.append(f"{case}: {metric} exceeds {gate}")
            if (
                gates.get("max_preemptions") is not None
                and "max_preemptions" not in not_enforced
                and sample.get("preemptions") is not None
                and sample["preemptions"] > gates["max_preemptions"]
            ):
                reasons.append(f"{case}: preemptions exceeds max_preemptions")
            if (
                gates.get("min_throughput_stability") is not None
                and "min_throughput_stability" not in not_enforced
                and sample.get("throughput_decay_ratio") is not None
                and sample["throughput_decay_ratio"] < gates["min_throughput_stability"]
            ):
                reasons.append(
                    f"{case}: throughput_decay_ratio {sample['throughput_decay_ratio']:.4f} "
                    f"below min_throughput_stability ({gates['min_throughput_stability']:.4f})"
                )
        spec[case] = {key: _arm_medians(a, b, key) for key in SPEC_METRICS}
        before, after = [s.get(speed_key) for s in a], [s.get(speed_key) for s in b]
        if None in before + after:
            reasons.append(f"{case}: speed metric {speed_key} not measured")
            case_speedups[case] = None
            continue
        ratio = _median_ratio(after, before) if lower_is_better else _median_ratio(before, after)
        ratios.append(ratio)
        case_speedups[case] = ratio
        if ratio < 1 - gates["max_case_regression"]:
            reasons.append(f"{case}: {speed_key} regression ({ratio:.4f}x)")
        base_cv, raw_base_cv, base_cv_scope = _repetition_dispersion(a, speed_key, cv_method)
        cand_cv, raw_cand_cv, cand_cv_scope = _repetition_dispersion(b, speed_key, cv_method)
        base_limit = _case_cv_limit(gates["max_cv"], case)
        if base_limit is not None:
            eff_limit = (
                max(base_limit, adaptive_factor * base_cv)
                if adaptive_factor is not None
                else base_limit
            )
            case_stability[case] = {
                "method": cv_method,
                "scope": cand_cv_scope if cand_cv_scope == base_cv_scope else f"{base_cv_scope}/{cand_cv_scope}",
                "baseline_cv": round(base_cv, 6),
                "candidate_cv": round(cand_cv, 6),
                "raw_baseline_cv": round(raw_base_cv, 6),
                "raw_candidate_cv": round(raw_cand_cv, 6),
                "effective_limit": round(eff_limit, 6),
            }
            if adaptive_factor is not None:
                if cand_cv > eff_limit:
                    reasons.append(
                        f"{case}: unstable candidate repetitions CV={cand_cv:.4f} "
                        f"(limit {eff_limit:.4f}, baseline CV={base_cv:.4f})"
                    )
            else:
                for cv in (base_cv, cand_cv):
                    if cv > eff_limit:
                        reasons.append(f"{case}: unstable repetitions CV={cv:.4f}")
    shifts = {case: m["accept_len"]["ratio"] for case, m in spec.items() if m["accept_len"]}
    correctness_mode = gates.get("correctness_mode", "strict")
    al_gate = gates["max_accept_len_shift"]
    if al_gate is None:
        not_enforced["max_accept_len_shift"] = (
            "disabled in semantic correctness_mode"
            if correctness_mode == "semantic"
            else "not configured"
        )
    elif not shifts:
        not_enforced["max_accept_len_shift"] = "accept_len not measured"
    else:
        for case, r in shifts.items():
            limit = al_gate.get(case, al_gate.get("default")) if isinstance(al_gate, dict) else al_gate
            if limit is None:
                continue
            if abs(r - 1) > limit:
                if isinstance(al_gate, dict):
                    reasons.append(
                        f"{case}: accept length ratio {r:.4f} outside 1 +/- {limit:g} (max_accept_len_shift)"
                    )
                else:
                    reasons.append(
                        f"{case}: accept length ratio {r:.4f} outside 1 +/- max_accept_len_shift"
                    )
    # Tail ratios compare medians over every repeat of both arms, not pairs: single A/A pairs
    # differ by more than any useful gate, while the case median and the geomean stay tight.
    tail = {}
    case_cap = 1 + gates["max_case_tail_regression"]
    for name, metric, gate in TAIL_GATES:
        by_case = {
            row["case_id"]: _median_ratio(
                [s[metric] for s in row["baseline_samples"]],
                [s[metric] for s in row["candidate_samples"]],
            )
            for row in rows
        }
        geomean = _geomean(list(by_case.values()))
        worst = max(by_case, key=by_case.get)
        tail[name] = {
            "geomean": geomean,
            "worst_case": by_case[worst],
            "worst_case_id": worst,
            "cases": by_case,
        }
        if geomean > 1 + gates[gate]:
            reasons.append(f"geomean {metric} ratio {geomean:.4f} exceeds 1 + {gate}")
        reasons.extend(
            f"{case}: {metric} ratio {r:.4f} exceeds 1 + max_case_tail_regression"
            for case, r in by_case.items()
            if r > case_cap
        )
    speedup = _geomean(ratios) if ratios else None
    if speedup is not None and speedup < gates["min_speedup"]:
        reasons.append(f"geomean speedup {speedup:.4f} below minimum")
    return {
        "accepted": not reasons,
        "correctness_mode": correctness_mode,
        "speed_metric": gates["speed_metric"],
        "speedup": speedup,
        "reasons": sorted(set(reasons)),
        "case_speedups": case_speedups,
        "case_metrics": _finite_or_null(spec),
        "case_stability": _finite_or_null(case_stability),
        "raw_cache_hit_rates": raw_cache_rates,
        "tail": _finite_or_null(tail),
        "cache_hit_rates": cache_rates,
        "gates_not_enforced": not_enforced,
    }


def _finite_or_null(value):
    # A zero baseline p99 makes a tail ratio inf, which JSON cannot hold; the reason already names it.
    if isinstance(value, dict):
        return {k: _finite_or_null(v) for k, v in value.items()}
    return None if isinstance(value, float) and not math.isfinite(value) else value
