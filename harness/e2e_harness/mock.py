"""Deterministic CPU fixtures. Never selected automatically for a real run."""

from __future__ import annotations

import csv
import hashlib
import io
import tarfile
from pathlib import Path

from .agent import prompt_for
from .blocks import composite_names, is_layer_key
from .cell_driver import CELL_STAGES
from .cell_skills import install_cell_skills
from .config import digest, write_json
from .evidence import file_hash
from .task_contract import SEEDS_DIR, agents_template, device_doc, pct, render_additional_md, render_agents

# CPU fixture profile: the dense FFN is below the 5% threshold and is tuned inside the layer.
FIXTURE_BLOCKS = {
    "attn": ("Attention.forward", 0.30),
    "moe": ("MoE.forward", 0.55),
    "ffn": ("DenseMLP.forward", 0.02),
}
FIXTURE_NOISE = 0.004
FIXTURE_KEEP = 0.005


class MockBackend:
    def execute(self, req, stop, fds):
        folder = Path(req["output_path"]).parent
        write_json(req["request_path"], req)
        Path(req["prompt_path"]).write_text(prompt_for(req))
        if (
            req["config"].get("simulate_retry")
            and req.get("block_id") == "attn"
            and folder.name == "attempt-1"
        ):
            raise RuntimeError("CPU fixture: transient optimizer failure")
        out = {k: req[k] for k in ("run_id", "job_id", "attempt_id", "config_id")}
        out.update(status="ok", simulated=True)
        if req.get("skills", {}).get("entries"):
            out["skill_receipt"] = {e["id"]: e["sha256"] for e in req["skills"]["entries"]}
        stage = req["stage"]
        cases = [c["id"] for c in req["matrix"]]

        def ref(path):
            return {"path": str(path), "sha256": file_hash(path)}

        if stage == "discover":
            speculation = req["parallel"]["speculation"]
            if speculation == "auto":
                speculation = "draft"
            caps = {
                s: {
                    "supported": True,
                    "reason": "CPU fixture capability",
                    "source_refs": ["fixture:capability"],
                    "gpus": req["parallel"]["world_size"],
                    "task_ids": [f"fixture-{s}"],
                }
                for s in composite_names(req["parallel"])
            }
            out.update(
                capabilities=caps,
                speculation=speculation,
                deployment_contract={
                    "model": "CPU_FIXTURE",
                    "seed": 42,
                    "sampling": "greedy",
                    "quality": "fixture",
                },
            )
            sim_auto_lp = req["config"].get("simulate_auto_layer_plan")
            if isinstance(sim_auto_lp, dict):
                sim_blocks = sim_auto_lp.get("blocks") or FIXTURE_BLOCKS
                out["block_plan"] = {
                    "schema_version": 1,
                    "blocks": [
                        {
                            "id": bid,
                            "operations": [f"fixture:{symbol}"],
                            "engine_binding": {"symbol": symbol, "call": "fixture(rows) -> rows"},
                            "supported": True,
                            "reason": "CPU fixture block",
                            "source_refs": ["fixture:source"],
                            "gpus": 1,
                            "task_ids": [f"fixture-{bid}"],
                        }
                        for bid, (symbol, _share) in sim_blocks.items()
                    ],
                }
                if sim_auto_lp.get("layer_plan"):
                    out["layer_plan"] = sim_auto_lp["layer_plan"]
            else:
                out["block_plan"] = {
                    "schema_version": 1,
                    "blocks": [
                        {
                            "id": bid,
                            "operations": [f"fixture:{symbol}"],
                            "engine_binding": {"symbol": symbol, "call": "fixture(rows) -> rows"},
                            "supported": True,
                            "reason": "CPU fixture block",
                            "source_refs": ["fixture:source"],
                            "gpus": 1,
                            "task_ids": [f"fixture-{bid}"],
                        }
                        for bid, (symbol, _share) in FIXTURE_BLOCKS.items()
                    ],
                }
        elif stage == "capture":
            out["captures"] = [
                {
                    "case_id": c,
                    "modules": [
                        {
                            "name": "attention",
                            "phase": "verify",
                            "rank": 0,
                            "dtype": "bf16",
                            "kv_layout": "paged",
                            "actual_m": 8,
                            "padded_m": 8,
                            "kv_length_min": 1024,
                            "kv_length_max": 2048,
                        }
                    ],
                }
                for c in cases
            ]
            out["task_contracts"] = {
                s: [
                    {
                        "task_id": cap["task_ids"][0],
                        "benchmarks_sha": digest(cases),
                        "precision_contract": {"rtol": 0.01, "atol": 0.01},
                        "workload_ids": cases,
                        "coverage_case_ids": cases,
                    }
                ]
                for s, cap in req["capabilities"].items()
                if cap["supported"]
            }
            for row in out["captures"]:
                template = row["modules"][0]
                row["modules"] = [
                    {**template, "block_id": key.split(":", 1)[1]}
                    for key, cap in req["capabilities"].items()
                    if key.startswith("block:") and cap["supported"]
                ]
            for key, contracts in out["task_contracts"].items():
                for contract in contracts:
                    fixture_block_task(contract, key, req, folder, cases, ref)
            archetypes = (req.get("parallel") or {}).get("layer_archetypes") or []
            if archetypes:
                out["archetype_coverage"] = [a["id"] for a in archetypes]
        elif stage in CELL_STAGES:
            evaluations, exports = [], []
            for idx, contract in enumerate(req["task_contracts"]):
                sub = digest([req["job_id"], contract["task_id"]])[:16]
                kernel = folder / (f"kernel_{idx}.py" if len(req["task_contracts"]) > 1 else "kernel.py")
                kernel.write_text("# CPU fixture only; not an executable GPU kernel.\n")
                pass_no = int(req.get("pass_no", 1))
                sim_speed = round(1.2 + 0.08 * max(0, pass_no - 1), 4)
                export_ref = ref(kernel)
                receipt_path = folder / (f"receipt_{idx}.json" if len(req["task_contracts"]) > 1 else "receipt.json")
                write_json(
                    receipt_path,
                    {
                        "schema_version": 1,
                        "source": "authoritative",
                        "simulated": bool(req.get("simulate", True)),
                        "task_id": contract["task_id"],
                        "submission_id": sub,
                        "benchmarks_sha": contract["benchmarks_sha"],
                        "precision_sha": digest(contract["precision_contract"]),
                        "workload_results": [
                            {
                                "workload_id": wid,
                                "passed": True,
                                "baseline_ms": 10.0,
                                "kernel_ms": round(10.0 / sim_speed, 4),
                            }
                            for wid in contract["workload_ids"]
                        ],
                        "exports": [export_ref],
                    },
                )
                evaluations.append(
                    {
                        "task_id": contract["task_id"],
                        "submission_id": sub,
                        "receipt": ref(receipt_path),
                    }
                )
                exports.append(export_ref)
            out.update(
                evaluations=evaluations,
                kernel_exports=exports,
                best={"submission_id": sub, "all_geomean": sim_speed},
            )
            if stage == "layer":
                block_seeds = [
                    s
                    for s in (req.get("seeds") or [])
                    if isinstance(s, dict)
                    and (".block." in str(s.get("source") or "") or str(s.get("name") or "").startswith("block-"))
                ]
                if block_seeds:
                    out["inherited_seeds"] = [
                        {
                            "name": s["name"],
                            "source": s["source"],
                            "submission_id": s["submission_id"],
                            "status": "inherited",
                        }
                        for s in block_seeds
                    ]
            if req.get("skills", {}).get("entries"):
                out["cell_skill_receipts"] = []
                for i, contract in enumerate(req["task_contracts"]):
                    cell = folder / f"fixture-cell-{i}"
                    install_cell_skills(req["skills_manifest"], cell, "/cpu-fixture")
                    out["cell_skill_receipts"].append(
                        {
                            "task_id": contract["task_id"],
                            "manifest": ref(cell / "skill-staging.json"),
                        }
                    )
        elif stage == "reprofile":
            reprofs = req["config"].get("simulate_reprofiles") or {}
            custom = reprofs.get(str(req["round"])) or reprofs.get(req["job_id"])
            if isinstance(custom, dict) and custom.get("step_breakdown"):
                breakdown = custom["step_breakdown"]
            else:
                # Default fixture: after round 1 compresses middle layers, out-of-layer host idle
                # rises above threshold; after a serving_host round, host idle drops near zero.
                host_idle = 0.10 if req.get("track") == "serving_host" else 2.20
                in_layer = 8.60
                edge = 0.90
                draft = 1.80
                ool_active = 0.40
                total = round(in_layer + edge + draft + ool_active + host_idle, 3)
                ool_share = round((ool_active + host_idle) / total, 4)
                idle_share = round(host_idle / total, 4)
                breakdown = {
                    "basis": "cpu_fixture_trace",
                    "total_step_ms": total,
                    "unprofiled_step_ms": round(total / 1.11, 3),
                    "profiler_inflation": 1.11,
                    "buckets": {
                        "in_layer": in_layer,
                        "edge_layers": edge,
                        "spec_draft": draft,
                        "out_of_layer_active": ool_active,
                        "out_of_layer_host_idle": host_idle,
                    },
                    "out_of_layer_share": ool_share,
                    "host_idle_share": idle_share,
                }
            shares = (
                custom["block_shares"]
                if isinstance(custom, dict) and custom.get("block_shares")
                else {b: share for b, (_s, share) in FIXTURE_BLOCKS.items()}
            )
            profile = folder / f"reprofile-r{req['round']}.json"
            write_json(profile, {"simulated": True, "step_breakdown": breakdown, "shares": shares})
            out.update(
                step_breakdown=breakdown,
                block_shares=shares,
                share_evidence=ref(profile),
            )
            if isinstance(custom, dict) and custom.get("layer_variant_shares"):
                out["layer_variant_shares"] = custom["layer_variant_shares"]
        elif stage == "serving_opt":
            pass_no = int(req.get("pass_no", 1))
            base_ms = 12.0 - 0.8 * max(0, pass_no - 1)
            cand_ms = round(base_ms - 1.1, 3)
            out.update(
                correctness_passed=True,
                candidate_commit=f"cpu-fixture-serving-opt-r{req['round']}-p{pass_no}",
                launch_argv=["echo", "CPU fixture: launch serving_opt"],
                rollback_argv=["echo", "CPU fixture: rollback serving_opt"],
                changes=[
                    {
                        "name": f"fixture-host-fusion-p{pass_no}",
                        "env_flag": "FIXTURE_HOST_FAST=1",
                        "guard": "batch_size == 1 and single_request",
                        "mechanism": "Fuse metadata preparation and skip no-op staged writes",
                        "files": ["worker/runner.py"],
                    }
                ],
                serving_ab={
                    "order": "ABBA",
                    "baseline_median_ms": base_ms,
                    "candidate_median_ms": cand_ms,
                    "speedup": round(base_ms / cand_ms, 4),
                    "sanity_passed": True,
                },
                step_breakdown_before={
                    "basis": "cpu_fixture_trace",
                    "total_step_ms": 13.9,
                    "buckets": {"in_layer": 8.6, "edge_layers": 0.9, "spec_draft": 1.8, "out_of_layer_active": 0.4, "out_of_layer_host_idle": 2.2},
                    "out_of_layer_share": 0.187,
                    "host_idle_share": 0.158,
                },
                step_breakdown_after={
                    "basis": "cpu_fixture_trace",
                    "total_step_ms": 11.8,
                    "buckets": {"in_layer": 8.6, "edge_layers": 0.9, "spec_draft": 1.8, "out_of_layer_active": 0.4, "out_of_layer_host_idle": 0.1},
                    "out_of_layer_share": 0.042,
                    "host_idle_share": 0.008,
                },
                coverage={"route_hits": 120, "fallback_rate": 0.0},
            )
        elif stage == "optimize":
            stop_now = bool(req["config"].get("simulate_optimize_stop_round") == req["round"])
            no_changes = bool(stop_now and req["config"].get("simulate_optimize_no_changes"))
            out["summary"] = (
                f"CPU fixture autonomous round {req['round']}: physical floor reached"
                if stop_now
                else f"CPU fixture autonomous round {req['round']}: fused bottleneck kernel and cut host dispatch"
            )
            if stop_now:
                out["stop"] = True
            if no_changes:
                out["no_changes"] = True
            else:
                out.update(
                    correctness_passed=True,
                    candidate_commit=f"cpu-fixture-optimize-r{req['round']}",
                    launch_argv=["echo", "CPU fixture: launch optimize"],
                    rollback_argv=["echo", "CPU fixture: rollback optimize"],
                )
        elif stage == "compose":
            sources = [
                {"name": s["job_id"], "ref": s.get("commit") or "cpu-fixture", "track": "parallel"}
                for s in (req.get("compose_sources") or [])
            ] + [
                {"name": b["name"], "ref": b.get("commit") or "imported", "track": b.get("track", "external")}
                for b in (req.get("imported_branches") or [])
            ]
            if not sources:
                sources = [{"name": "fixture-composed", "ref": "cpu-fixture-compose", "track": "compose"}]
            out.update(
                correctness_passed=True,
                candidate_commit=f"cpu-fixture-compose-r{req['round']}",
                launch_argv=["echo", "CPU fixture: launch compose"],
                rollback_argv=["echo", "CPU fixture: rollback compose"],
                composed_sources=sources,
                hook_audit=[
                    {
                        "hook_point": "ModelRunner.load_model",
                        "owners": [s["name"] for s in sources],
                        "chaining_verified": True,
                        "notes": "CPU fixture hook chaining verified",
                    }
                ],
                coverage={"route_hits": {"composed": 128}, "fallback_rate": 0.0},
            )
        elif stage == "integrate":
            out.update(
                correctness_passed=True,
                candidate_commit="cpu-fixture-commit",
                launch_argv=["echo", "CPU fixture: launch"],
                rollback_argv=["echo", "CPU fixture: rollback"],
                routes=[{"name": "fixture", "fallback_predicate": "unsupported shape"}],
            )
        elif stage == "round":
            out.update(
                correctness_passed=True,
                rounds=[
                    {
                        "case_id": c,
                        "verify_ms": 8,
                        "draft_ms": 1,
                        "accept_ms": 0.5,
                        "state_commit_ms": 0.5,
                        "round_ms": 10,
                        "accepted_tokens": 4,
                    }
                    for c in cases
                ],
            )
        elif stage == "review":
            rctx = req.get("review_context") or {}
            reviews = req["config"].get("simulate_stage_reviews") or {}
            target = rctx.get("target", "block")
            bid = rctx.get("block_id")
            pno = rctx.get("pass_no", 1)
            key = f"{target}.{bid}.p{pno}" if bid else f"{target}.p{pno}"
            entry = reviews.get(req["job_id"]) or reviews.get(key) or reviews.get("default") or "proceed"
            if isinstance(entry, dict):
                chosen = entry.get("decision", "proceed")
                next_focus = entry.get("next_focus", ["fixture-deeper-fusion"] if chosen == "continue" else [])
                avoid = entry.get("avoid", [])
                reason = entry.get("reason", f"CPU fixture review {key}={chosen}")
                headroom = entry.get("estimated_headroom_pct", 3.5 if chosen == "continue" else 0.3)
            else:
                chosen = str(entry)
                next_focus = ["fixture-deeper-fusion"] if chosen == "continue" else []
                avoid = ["fixture-dead-end"] if chosen == "continue" else []
                reason = f"CPU fixture review {key}={chosen}"
                headroom = 3.5 if chosen == "continue" else 0.3
            out.update(
                decision=chosen,
                reason=reason,
                estimated_headroom_pct=headroom,
                next_focus=next_focus,
                avoid=avoid,
                roofline_analysis=(
                    entry.get("roofline_analysis")
                    if isinstance(entry, dict) and entry.get("roofline_analysis")
                    else {
                        "summary": f"CPU fixture roofline check for {key}",
                        "utilization_pct": 68.0 if chosen == "continue" else 89.0,
                        "bottleneck": "memory_bandwidth",
                    }
                ),
                task_audit=(
                    entry.get("task_audit")
                    if isinstance(entry, dict) and entry.get("task_audit")
                    else {
                        "task_definition_valid": True,
                        "test_cases_valid": True,
                        "issues": [],
                        "recommendations": [],
                    }
                ),
            )
            if rctx.get("e2e_probe") or (isinstance(entry, dict) and entry.get("e2e_probe")):
                out["e2e_probe"] = (
                    entry.get("e2e_probe")
                    if isinstance(entry, dict) and entry.get("e2e_probe")
                    else {
                        "ran": True,
                        "passed": True,
                        "semantic_passed": True,
                        "speedup": 1.04,
                        "patch_applied": True,
                        "notes": f"CPU fixture patch E2E probe for {key}",
                    }
                )
        elif stage == "decide":
            ctx = req.get("decision_context") or {}
            policy_dec = req["config"].get("simulate_decisions", {})
            raw_choice = policy_dec.get(str(req["round"]))
            if isinstance(raw_choice, dict):
                chosen = raw_choice.get("decision", "stop")
                out.update(
                    decision=chosen,
                    reason=raw_choice.get("reason", f"CPU fixture round {req['round']} decision={chosen}"),
                    estimated_headroom_pct=raw_choice.get("estimated_headroom_pct", 2.0 if chosen == "continue" else 0.2),
                    next_focus=raw_choice.get("next_focus", ["fixture-next"] if chosen == "continue" else []),
                    finalize=raw_choice.get("finalize", chosen == "stop"),
                )
                for extra_k in ("next_track", "re_capture", "focus_blocks", "focus_layer_variants", "avoid", "wall_override_reason"):
                    if extra_k in raw_choice:
                        out[extra_k] = raw_choice[extra_k]
            else:
                chosen = raw_choice
                if chosen is None:
                    chosen = "continue" if req["round"] < ctx.get("max_rounds", 2) else "stop"
                out.update(
                    decision=chosen,
                    reason=f"CPU fixture round {req['round']} decision={chosen}",
                    estimated_headroom_pct=2.0 if chosen == "continue" else 0.2,
                    next_focus=["fixture-layer-fusion"] if chosen == "continue" else [],
                    finalize=(chosen == "stop"),
                )
        elif stage in ("baseline", "e2e", "e2e_full"):

            def samples(candidate):
                speed = (1.15 + 0.03 * max(0, req['round'] - 1)) if candidate else 1.0
                return [
                    {
                        "output_tokens": 10000,
                        "elapsed_s": 10 / speed,
                        "throughput": 1000 * speed,
                        "ttft_p99_ms": 20,
                        "tpot_p99_ms": 4 / speed,
                        "peak_memory_gb": 10,
                        "error_rate": 0,
                        "fallback_rate": 0,
                        "route_hits": 100,
                    }
                    for _ in range(req["config"]["gates"]["repeats"])
                ]

            out["measurements"] = []
            for c in cases:
                row = {
                    "case_id": c,
                    "comparison_id": req["comparison_ids"][c],
                    # Round 2's candidate fails quality in fixed mode, unless simulate_round2_pass is set.
                    "quality_passed": (
                        stage in ("baseline", "e2e_full")
                        or req["round"] != 2
                        or bool(req["config"].get("simulate_round2_pass"))
                    ),
                }
                if stage == "baseline":
                    row["samples"] = samples(False)
                else:
                    row.update(
                        order="ABBA",
                        baseline_samples=samples(False),
                        candidate_samples=samples(True),
                    )
                out["measurements"].append(row)
            if stage == "e2e" and req["config"].get("simulate_fast_e2e"):
                out["acceptance"] = {"suite": "fast", "final": False}
            elif stage == "e2e_full":
                out["acceptance"] = {"suite": "full", "final": True}
            if stage == "baseline":
                sim_auto_lp = req["config"].get("simulate_auto_layer_plan")
                if req.get("block_plan") is not None:
                    if isinstance(sim_auto_lp, dict) and sim_auto_lp.get("blocks"):
                        out["block_shares"] = {
                            b: share for b, (_s, share) in sim_auto_lp["blocks"].items()
                        }
                    else:
                        out["block_shares"] = {b: share for b, (_s, share) in FIXTURE_BLOCKS.items()}
                    profile = folder / "block-shares.json"
                    write_json(profile, {"simulated": True, "shares": out["block_shares"]})
                    out["share_evidence"] = ref(profile)
                if isinstance(sim_auto_lp, dict) and sim_auto_lp.get("layer_variant_shares"):
                    out["layer_variant_shares"] = dict(sim_auto_lp["layer_variant_shares"])
                if (req.get("config", {}).get("gates") or {}).get("require_baseline_smoke"):
                    out["baseline_smoke"] = {
                        "passed": True,
                        "checks": [
                            {"name": "parity_smoke", "passed": True, "detail": "CPU fixture parity"},
                            {"name": "preflight_schema", "passed": True, "detail": "CPU fixture preflight"},
                        ],
                    }
        raw = folder / "raw.json"
        write_json(raw, {"WARNING": "CPU SIMULATION - NOT GPU EVIDENCE", "data": out})
        out["artifacts"] = [ref(raw)]
        write_json(req["output_path"], out)


def fixture_block_task(contract, key, req, folder, cases, ref):
    tid = contract["task_id"]
    cap = req["capabilities"][key]
    symbol = (cap.get("engine_binding") or {}).get("symbol")
    if key.startswith("block:"):
        contract["block_id"] = key.split(":", 1)[1]
    if symbol:
        contract["engine_binding"] = symbol
    evidence = {
        "precision": {"tolerance": {"rtol": 0.01}, "engine_reference": "CPU fixture"},
        "workload": {"cases": cases, "note": "CPU fixture only"},
        "dump": {"cases": cases, "note": "CPU fixture only"},
        "smoke": {"passed": True, "workloads": cases},
        "noise": {
            "runs": 2,
            "per_workload": {c: FIXTURE_NOISE for c in cases},
            "keep_threshold": FIXTURE_KEEP,
        },
        "baseline_table": {"unit": "us", "per_workload": {c: 100.0 for c in cases}},
    }
    recipe = {}
    for role, data in evidence.items():
        path = folder / f"{tid}-{role}.json"
        write_json(path, {"simulated": True, **data})
        recipe[role] = ref(path)
    contract["recipe_evidence"] = recipe
    rows = "\n".join(f"| `{c}` | 100.0 |" for c in cases)
    start = (
        f"Start from the operator seeds in repo/{SEEDS_DIR}."
        if is_layer_key(key)
        else "No prior judged best."
    )
    sections = {
        "Objective": f"CPU fixture task {tid}.",
        "Scoring and submission": f"Keep a change only when it beats the best by more than {pct(FIXTURE_KEEP)}.",
        "Start here": start,
        "Candidate contract": f"Bound in front of `{symbol or 'Layer.forward'}`.",
        "Rules (binding)": "CPU fixture.",
        "Correctness": "CPU fixture.",
        "Workloads": "| workload | baseline us |\n|---|---:|\n" + rows,
        "Back into the engine": "CPU fixture.",
    }
    task_md = folder / f"{tid}-TASK.md"
    task_md.write_text(
        f"# {tid}\n\n" + "\n\n".join(f"## {h}\n\n{b}" for h, b in sections.items()) + "\n"
    )
    contract["task_md"] = ref(task_md)
    stage = "block" if key.startswith("block:") else ("layer" if is_layer_key(key) else "route")
    cell_cfg = req["config"].get("cell") or {}
    if device_doc(req["config"], stage) is not None and not cell_cfg.get("agents_template"):
        add_slots = {
            "task_id": tid,
            "profile_focus": "Profile the widest and narrowest fixture cases.",
            "attempt_topics": "fixture, measurement",
            "workload_provenance": "CPU fixture rows.",
            "keep_threshold": pct(FIXTURE_KEEP),
            "bench_command": f"bash scripts/bench_kernel.sh {tid} solution/kernel.py",
        }
        add_md = folder / f"{tid}-ADDITIONAL.md"
        add_md.write_text(render_additional_md(**add_slots))
        contract["additional_md"] = ref(add_md)
        contract["additional_slots"] = add_slots
    else:
        slots = {
            "task_id": tid,
            "environment": "CPU fixture image.",
            "mounts": "CPU fixture mounts.",
            "gpu_lease": "one whole, exclusive GPU",
            "bench_command": f"bash scripts/bench_kernel.sh {tid} solution/kernel.py",
            "profile_focus": "Profile the widest and narrowest fixture cases.",
            "attempt_topics": "e.g. fixture, measurement",
            "keep_threshold": pct(FIXTURE_KEEP),
            "network": "No network in the CPU fixture.",
            "workload_provenance": "CPU fixture rows.",
        }
        agents = folder / f"{tid}-AGENTS.md"
        agents.write_text(render_agents(agents_template(req["config"], stage).read_text(), slots))
        contract["agents_md"] = ref(agents)
        contract["agents_slots"] = slots


def demo_config():
    return {
        "model": {"repo": ".", "weights": "CPU_FIXTURE"},
        "optimizer": {"repo": ".", "kind": "hiker"},
        "batch_sizes": [1, 4],
        "batch_scope": "per_dp_rank",
        "gpu_pool": {"ids": [0, 1, 2, 3]},
        "parallel": [
            {
                "name": name,
                "world_size": 4,
                "tp": 4,
                "dp": 4,
                "rank_mapping": "attention DP and TP share four ranks",
                "speculation": spec,
                "routes": routes,
            }
            for name, spec, routes in (
                (
                    "layout-a",
                    "draft_a",
                    [
                        {"id": "draft_extend", "after": ["layer"], "instructions": "fixture draft extend"},
                        {"id": "draft_chain", "after": ["draft_extend"], "instructions": "fixture draft chain"},
                    ],
                ),
                ("layout-b", "draft_b", [{"id": "draft_b", "after": ["layer"], "instructions": "fixture draft"}]),
            )
        ],
        "lengths": [
            {
                "name": "short",
                "distribution": "uniform",
                "input_tokens": [1024, 2048],
                "output_tokens": 32,
            },
            {
                "name": "mixed",
                "distribution": "bimodal",
                "input_tokens": [1024, 32768],
                "output_tokens": 32,
            },
        ],
        "budget": {
            "wall_seconds": 3600,
            "stage_seconds": 60,
            "queue_seconds": 60,
            "attempts": 2,
            "rounds": 2,
            "workers": 4,
        },
        "simulate_retry": True,
        "agent": {"argv": ["cpu-fixture-agent", "{prompt}"]},
        "cell": {
            "agents_template": str(Path(__file__).with_name("fixtures") / "AGENTS.cpu-fixture.md.in"),
            "driver": {
                "hours": {"block": 0.01, "layer": 0.01, "route": 0.01},
                "setup_seconds": 30,
                "launch": ["cpu-fixture-cell"],
                "result": {"kind": "command", "argv": ["cpu-fixture-collect", "{output}"]},
            }
        },
    }
