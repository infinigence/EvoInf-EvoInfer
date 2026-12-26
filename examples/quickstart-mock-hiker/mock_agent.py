#!/usr/bin/env python3
"""Deterministic mock stage agent for the open-source zero-GPU quickstart flow.

Runs under the REAL EvoInf-EvoInfer Controller (`simulate=False`, strict contract mode)
together with `mock_hiker/` and `mock_model/`. Replace this wrapper with your real
coding-agent CLI when running on actual hardware.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from e2e_harness.blocks import composite_names, is_layer_key
from e2e_harness.cell_skills import install_cell_skills
from e2e_harness.config import digest, read_json, write_json
from e2e_harness.task_contract import SEEDS_DIR, agents_template, pct, render_agents

BLOCKS = {
    "attn": ("model_plugin.AttentionBlock.forward", 0.39),
    "moe": ("model_plugin.MoeBlock.forward", 0.48),
    "ffn": ("model_plugin.DenseFfnBlock.forward", 0.02),
}

FROZEN_REFERENCE_PY = '''"""Engine-faithful reference implementation for __TASK_ID__."""
from __future__ import annotations


def run(xs, scale=1.0, layer_id=0):
    offset = (layer_id % 7) * 0.001
    return [x * scale + offset for x in xs]
'''

FROZEN_EVAL_PY = '''#!/usr/bin/env python3
"""Self-contained frozen evaluator for __TASK_ID__ (eager + rotated replay + negative controls)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rel_l2(a, b):
    num = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    den = max(math.sqrt(sum(y ** 2 for y in b)), 1e-12)
    return num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--speedup", type=float, default=1.0)
    ap.add_argument("--inject-fault", default=None, choices=["scale_1p1", "drop_offset"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    op_dir = Path(__file__).resolve().parent
    ref_mod = load_module(op_dir / "reference.py", "frozen_ref")
    cand_mod = load_module(Path(args.candidate).resolve(), "cand_mod")
    workloads = [json.loads(line) for line in (op_dir / "workload.jsonl").read_text().splitlines() if line.strip()]

    results = []
    all_passed = True
    for w in workloads:
        wid = w["uuid"]
        base_ms = float(w["baseline_ms"])
        passed = True
        max_err = 0.0
        # Dual-phase check: eager + rotated inputs across >= 3 distinct layers.
        for phase_shift in (0.0, 0.25):
            for layer_id in w["layers"]:
                xs = [float(v) + phase_shift for v in w["sample_inputs"]]
                ref_out = ref_mod.run(xs, scale=1.0, layer_id=layer_id)
                if args.inject_fault == "scale_1p1":
                    cand_out = [v * 1.1 for v in cand_mod.run(xs, scale=1.0, layer_id=layer_id)]
                elif args.inject_fault == "drop_offset":
                    cand_out = [v - 0.05 for v in cand_mod.run(xs, scale=1.0, layer_id=layer_id)]
                else:
                    cand_out = cand_mod.run(xs, scale=1.0, layer_id=layer_id)
                err = rel_l2(cand_out, ref_out)
                max_err = max(max_err, err)
                if err > 0.01:
                    passed = False
        all_passed = all_passed and passed
        results.append(
            {
                "workload_id": wid,
                "passed": passed,
                "max_rel_l2": round(max_err, 6),
                "baseline_ms": base_ms,
                "kernel_ms": round(base_ms / max(args.speedup, 0.01), 4),
            }
        )

    out_data = {"passed": all_passed, "workload_results": results}
    Path(args.out).write_text(json.dumps(out_data, indent=2) + "\\n")


if __name__ == "__main__":
    main()
'''


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_ref(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": sha256_file(path)}


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def commit_all(repo: Path, message: str) -> str:
    git(repo, "add", "-A")
    if git(repo, "status", "--porcelain"):
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=Mock Agent",
                "-c",
                "user.email=mock@e2e-opt.local",
                "commit",
                "-qm",
                message,
            ],
            check=True,
        )
    return git(repo, "rev-parse", "HEAD")


def build_frozen_op(opt_workspace: Path, task_id: str, cases: list[str], gpus: int, folder: Path) -> tuple[str, dict, list[dict]]:
    op_dir = opt_workspace / "ops" / task_id
    op_dir.mkdir(parents=True, exist_ok=True)

    definition = {
        "name": task_id.split("/")[-1],
        "task_id": task_id,
        "gpus": gpus,
        "axes": ["batch_size", "length_distribution"],
        "inputs": [{"name": "xs", "dtype": "float32"}],
        "outputs": [{"name": "out", "dtype": "float32"}],
        "description": "See TASK.md for exact contract, workloads, and calibrated precision bounds.",
    }
    write_json(op_dir / "definition.json", definition)
    (op_dir / "reference.py").write_text(FROZEN_REFERENCE_PY.replace("__TASK_ID__", task_id))
    (op_dir / "eval.py").write_text(FROZEN_EVAL_PY.replace("__TASK_ID__", task_id))

    wl_lines = []
    for idx, cid in enumerate(cases):
        wl = {
            "uuid": cid,
            "axes": {"case_id": cid},
            "layers": [3, 27, 52],
            "sample_inputs": [float(idx + 1) * 0.25 + j * 0.1 for j in range(8)],
            "baseline_ms": round(0.20 + 0.03 * (idx % 5), 4),
            "tolerance": {},
        }
        wl_lines.append(json.dumps(wl))
    (op_dir / "workload.jsonl").write_text("\n".join(wl_lines) + "\n")

    # Run real pre-freeze smoke & negative-control verification on eval.py.
    smoke_out = folder / f"{task_id.replace('/', '_')}-eval-smoke.json"
    subprocess.run(
        [sys.executable, str(op_dir / "eval.py"), "--candidate", str(op_dir / "reference.py"), "--out", str(smoke_out)],
        check=True,
    )
    if not read_json(smoke_out).get("passed"):
        raise RuntimeError(f"smoke check failed for {task_id}")

    neg_controls = []
    for fault in ("scale_1p1", "drop_offset"):
        neg_out = folder / f"{task_id.replace('/', '_')}-neg-{fault}.json"
        subprocess.run(
            [
                sys.executable,
                str(op_dir / "eval.py"),
                "--candidate",
                str(op_dir / "reference.py"),
                "--inject-fault",
                fault,
                "--out",
                str(neg_out),
            ],
            check=True,
        )
        caught = not bool(read_json(neg_out).get("passed"))
        neg_controls.append({"name": fault, "caught": caught})

    eval_sha = sha256_file(op_dir / "eval.py")
    bench_sha = hashlib.sha256(
        (
            sha256_file(op_dir / "definition.json")
            + sha256_file(op_dir / "reference.py")
            + sha256_file(op_dir / "workload.jsonl")
            + eval_sha
        ).encode()
    ).hexdigest()
    precision_contract = {
        "evaluator_sha256": eval_sha,
        "gate": {"max_rel_l2": 0.01},
        "negative_controls": neg_controls,
    }
    return bench_sha, precision_contract, neg_controls


def main():
    req_path = Path(sys.argv[1]).resolve()
    req = read_json(req_path)
    folder = Path(req["output_path"]).parent
    stage = req["stage"]
    cases = [c["id"] for c in req["matrix"]]

    out = {k: req[k] for k in ("run_id", "job_id", "attempt_id", "config_id")}
    out.update(status="ok", simulated=False)
    if req.get("skills", {}).get("entries"):
        out["skill_receipt"] = {e["id"]: e["sha256"] for e in req["skills"]["entries"]}

    if stage == "discover":
        caps = {
            s: {
                "supported": True,
                "reason": "Mock serving plugin whole decoder layer with collectives",
                "source_refs": ["model_plugin.py:DecoderLayer.forward"],
                "gpus": req["parallel"]["world_size"],
                "task_ids": [f"E2E/{s}"],
            }
            for s in composite_names(req["parallel"])
        }
        out.update(
            capabilities=caps,
            speculation="none",
            deployment_contract={
                "model": "mock-model-plugin",
                "seed": 42,
                "sampling": "greedy",
                "quality": "mock-semantic",
            },
            block_plan={
                "schema_version": 1,
                "blocks": [
                    {
                        "id": bid,
                        "operations": [symbol],
                        "engine_binding": {"symbol": symbol, "call": f"{symbol}(xs, layer_id=...)"},
                        "supported": True,
                        "reason": f"Rank-local {bid} operator block",
                        "source_refs": [symbol],
                        "gpus": 1,
                        "task_ids": [f"E2E/block_{bid}"],
                    }
                    for bid, (symbol, _share) in BLOCKS.items()
                ],
            },
        )

    elif stage == "baseline":
        repeats = req["config"]["gates"]["repeats"]
        out["measurements"] = [
            {
                "case_id": cid,
                "comparison_id": req["comparison_ids"][cid],
                "quality_passed": True,
                "samples": [
                    {
                        "output_tokens": 8192,
                        "elapsed_s": 8.0,
                        "throughput": 1024.0,
                        "ttft_p99_ms": 18.0,
                        "tpot_p99_ms": 3.9,
                        "peak_memory_gb": 12.0,
                        "error_rate": 0.0,
                        "fallback_rate": 0.0,
                        "route_hits": 64,
                    }
                    for _ in range(repeats)
                ],
            }
            for cid in cases
        ]
        out["block_shares"] = {bid: share for bid, (_sym, share) in BLOCKS.items()}
        profile_path = folder / "baseline-shares.json"
        write_json(profile_path, {"shares": out["block_shares"], "cases": cases})
        out["share_evidence"] = file_ref(profile_path)

    elif stage == "capture":
        opt_ws = Path(req["optimizer_workspace"]).resolve()
        out["captures"] = [
            {
                "case_id": cid,
                "modules": [
                    {
                        "name": bid,
                        "block_id": bid,
                        "phase": "decode",
                        "rank": 0,
                        "dtype": "float32",
                        "kv_layout": "paged",
                        "actual_m": 8,
                        "padded_m": 8,
                        "kv_length_min": 1024,
                        "kv_length_max": 32768,
                    }
                    for key, cap in req["capabilities"].items()
                    if key.startswith("block:") and cap["supported"]
                    for bid in [key.split(":", 1)[1]]
                ],
            }
            for cid in cases
        ]

        task_contracts = {}
        noise_val, keep_val = 0.004, 0.005
        for key, cap in req["capabilities"].items():
            if not cap["supported"]:
                continue
            tid = cap["task_ids"][0]
            gpus = int(cap.get("gpus", 1))
            bench_sha, prec_contract, neg_controls = build_frozen_op(opt_ws, tid, cases, gpus, folder)
            symbol = (cap.get("engine_binding") or {}).get("symbol")
            contract = {
                "task_id": tid,
                "benchmarks_sha": bench_sha,
                "precision_contract": prec_contract,
                "workload_ids": cases,
                "coverage_case_ids": cases,
            }
            if key.startswith("block:"):
                contract["block_id"] = key.split(":", 1)[1]
            if symbol:
                contract["engine_binding"] = symbol

            evidence_map = {
                "precision": {
                    "tolerance": {"max_rel_l2": 0.01},
                    "engine_reference": "model_plugin.py quantized reference",
                    "negative_controls": neg_controls,
                },
                "workload": {"cases": cases, "distributions": 5},
                "dump": {"cases": cases, "layers": [3, 27, 52], "phase": "steady_decode"},
                "smoke": {
                    "passed": True,
                    "workloads": cases,
                    "top_kernels": (
                        [
                            {"name": "flashinfer_moe_fp4_kernel", "self_cuda_ms": 0.14, "pct": 62.0},
                            {"name": "custom_all_reduce_push_kernel", "self_cuda_ms": 0.04, "pct": 18.0},
                        ]
                        if gpus > 1
                        else [{"name": f"prod_{key.replace(':', '_')}_kernel", "self_cuda_ms": 0.10, "pct": 85.0}]
                    ),
                },
                "noise": {
                    "runs": 2,
                    "per_workload": {c: noise_val for c in cases},
                    "keep_threshold": keep_val,
                },
                "baseline_table": {
                    "unit": "us",
                    "per_workload": {c: round(200.0 + 30.0 * (i % 5), 1) for i, c in enumerate(cases)},
                },
            }
            recipe = {}
            slug = tid.replace("/", "_")
            for role, payload in evidence_map.items():
                ep = folder / f"{slug}-{role}.json"
                write_json(ep, payload)
                recipe[role] = file_ref(ep)
            contract["recipe_evidence"] = recipe

            rows_md = "\n".join(f"| `{c}` | {200.0 + 30.0 * (i % 5):.1f} |" for i, c in enumerate(cases))
            start_note = (
                f"Start from the operator seeds in repo/{SEEDS_DIR}."
                if is_layer_key(key)
                else "Start from reference.py."
            )
            sections = {
                "Objective": f"Optimize `{tid}` for the mock serving plugin.",
                "Scoring and submission": f"Keep a change only when it beats best by more than {pct(keep_val)}.",
                "Start here": start_note,
                "Candidate contract": f"Bound in front of `{symbol or 'model_plugin.DecoderLayer.forward'}`.",
                "Rules (binding)": "Single-stream, stateless, never edit frozen eval/reference files.",
                "Correctness": "max_rel_l2 <= 0.01 across eager and rotated replay; all negative controls fail.",
                "Workloads": "| workload | baseline us |\n|---|---:|\n" + rows_md,
                "Back into the engine": "Vendor winning kernel into fused/hiker/<task>/ behind a default-OFF flag.",
            }
            task_md = folder / f"{slug}-TASK.md"
            task_md.write_text(
                f"# {tid}\n\n" + "\n\n".join(f"## {h}\n\n{b}" for h, b in sections.items()) + "\n"
            )
            contract["task_md"] = file_ref(task_md)

            slots = {
                "task_id": tid,
                "environment": "Python 3 mock runtime (zero-GPU quickstart).",
                "mounts": "Read-only skills & frozen ops/E2E task directory.",
                "gpu_lease": f"{gpus} mock device(s) via controller pool.",
                "bench_command": f"python3 ops/{tid}/eval.py --candidate solution/kernel.py",
                "profile_focus": "Cover all 5 intra-batch length distributions and batch widths.",
                "attempt_topics": "fusion, layout optimization, single-stream epilogue",
                "keep_threshold": pct(keep_val),
                "network": "Offline evaluation.",
                "workload_provenance": "Steady-state decode captures across layers 3, 27, 52.",
            }
            stage_kind = "block" if key.startswith("block:") else ("layer" if is_layer_key(key) else "route")
            tmpl = agents_template(req["config"], stage_kind)
            agents_md = folder / f"{slug}-AGENTS.md"
            agents_md.write_text(render_agents(tmpl.read_text(), slots))
            contract["agents_md"] = file_ref(agents_md)
            contract["agents_slots"] = slots
            task_contracts[key] = [contract]

        commit_all(opt_ws, "capture: register frozen mock Hiker E2E tasks")
        out["task_contracts"] = task_contracts

    elif stage in ("block", "layer", "route"):
        opt_ws = Path(req["optimizer_workspace"]).resolve()
        speed_by_stage = {"attn": 1.42, "moe": 1.12, "layer": 1.07}
        evaluations = []
        exports = []
        best = None
        cell_skill_receipts = []

        for idx, contract in enumerate(req["task_contracts"]):
            tid = contract["task_id"]
            role_key = req.get("block_id") or stage
            target_speed = speed_by_stage.get(role_key, 1.15)
            cell_out = folder / f"mock-hiker-cell-{idx}"
            cmd = [
                sys.executable,
                str(opt_ws / "run_cell.py"),
                "--optimizer-workspace",
                str(opt_ws),
                "--task-id",
                tid,
                "--benchmarks-sha",
                contract["benchmarks_sha"],
                "--precision-contract-json",
                json.dumps(contract["precision_contract"]),
                "--out-dir",
                str(cell_out),
                "--speedup",
                str(target_speed),
            ]
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            info = json.loads(proc.stdout)
            evaluations.append({"task_id": tid, "receipt": file_ref(Path(info["receipt"]))})
            exports.append(file_ref(Path(info["kernel"])))
            best = {
                "submission_id": info["submission_id"],
                "verdict": "authoritative",
                "all_geomean": info["all_geomean"],
                "score_mean": info["score_mean"],
            }
            if req.get("skills", {}).get("entries"):
                skill_cell = cell_out / "cell-home"
                install_cell_skills(req["skills_manifest"], skill_cell, "/mock-cell")
                cell_skill_receipts.append(
                    {"task_id": tid, "manifest": file_ref(skill_cell / "skill-staging.json")}
                )

        out.update(evaluations=evaluations, kernel_exports=exports, best=best)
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
        if cell_skill_receipts:
            out["cell_skill_receipts"] = cell_skill_receipts

    elif stage == "integrate":
        model_ws = Path(req["workspace"]).resolve()
        routes = []
        for seed in req.get("seeds") or []:
            role = seed.get("name", "layer").replace("block-", "")
            dst_dir = model_ws / "fused" / "hiker" / role
            dst_dir.mkdir(parents=True, exist_ok=True)
            copied = []
            for exp in seed.get("kernel_exports") or []:
                src = Path(exp["path"])
                if src.is_file():
                    dst = dst_dir / src.name
                    shutil.copy2(src, dst)
                    copied.append(f"{src.name} sha256={sha256_file(dst)}")
            (dst_dir / "VENDORED_FROM.txt").write_text(
                f"source={seed.get('source')}\n"
                f"submission_id={seed.get('submission_id')}\n"
                f"files={', '.join(copied)}\n"
                f"env_flag=MOCK_FUSED_{role.upper()}=1 (default OFF)\n"
            )
            routes.append(
                {
                    "name": f"hiker-{role}",
                    "env_flag": f"MOCK_FUSED_{role.upper()}=1",
                    "fallback_predicate": "MOCK_FUSED!=1 or unsupported shape",
                }
            )
        if not routes:
            routes.append({"name": "hiker-layer", "fallback_predicate": "MOCK_FUSED!=1"})
        commit_sha = commit_all(model_ws, "integrate: vendor verified mock Hiker kernels behind default-OFF flags")
        out.update(
            correctness_passed=True,
            candidate_commit=commit_sha,
            launch_argv=["env", "MOCK_FUSED=1", "MOCK_FUSED_LAYER=1", "python3", "model_plugin.py"],
            rollback_argv=["env", "MOCK_FUSED=0", "python3", "model_plugin.py"],
            routes=routes,
        )

    elif stage == "round":
        out.update(
            correctness_passed=True,
            rounds=[
                {
                    "case_id": cid,
                    "verify_ms": 6.4,
                    "draft_ms": 0.0,
                    "accept_ms": 0.4,
                    "state_commit_ms": 0.3,
                    "round_ms": 7.1,
                    "accepted_tokens": 1,
                }
                for cid in cases
            ],
        )

    elif stage in ("e2e", "e2e_full"):
        repeats = req["config"]["gates"]["repeats"]

        def make_samples(speedup: float):
            return [
                {
                    "output_tokens": 8192,
                    "elapsed_s": round(8.0 / speedup, 4),
                    "throughput": round(1024.0 * speedup, 2),
                    "ttft_p99_ms": 18.0,
                    "tpot_p99_ms": round(3.9 / speedup, 4),
                    "peak_memory_gb": 12.1,
                    "error_rate": 0.0,
                    "fallback_rate": 0.0,
                    "route_hits": 64,
                }
                for _ in range(repeats)
            ]

        out["measurements"] = [
            {
                "case_id": cid,
                "comparison_id": req["comparison_ids"][cid],
                "order": "ABBA",
                "quality_passed": True,
                "baseline_samples": make_samples(1.0),
                "candidate_samples": make_samples(1.19),
            }
            for cid in cases
        ]
        out["acceptance"] = {"suite": "full", "final": True}

    else:
        raise ValueError(f"unsupported stage in mock_agent: {stage}")

    raw_log = folder / f"{stage}-raw.json"
    write_json(raw_log, {"stage": stage, "job_id": req["job_id"], "status": "ok"})
    out["artifacts"] = [file_ref(raw_log)]
    write_json(req["output_path"], out)


if __name__ == "__main__":
    main()
