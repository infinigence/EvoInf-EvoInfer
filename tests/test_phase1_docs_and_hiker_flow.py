"""Phase 1 tests: 3-doc cell architecture (TASK.md/DEVICE.md/ADDITIONAL.md),
run-local EvoKernel flow generation, timings.csv seed_eval skip, non-empty skill
preflight, and EvoKernel patch capability detection."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness import cli
from e2e_harness.cell_campaign import Campaign
from e2e_harness.cell_driver import preflight_cell
from e2e_harness.config import load_config, referenced_files, write_json
from e2e_harness.hiker import cell as hiker_cell
from e2e_harness.mock import MockBackend, demo_config
from e2e_harness.engine import Controller
from e2e_harness.startup import check_cell_templates, check_hiker_repo_capabilities
from e2e_harness.task_contract import parse_attempt_topics, render_additional_md, validate_task_contract


VALID_TASK_MD = """# E2E/moe

## Objective
Optimize MoE block.

## Scoring
Keep threshold 0.5%.

## Start
Start from reference.py.

## Contract
Bound to `MoE.forward`.

## Rules
Single stream only.

## Correctness
Rel L2 <= 1.5e-2.

## Workloads
- `w1`

## Engine
`MoE.forward`
"""

VALID_DEVICE_MD = """# Device Handbook

## Environment & Mounts
Blackwell B300 container, `/sol-execbench:ro`.

## GPU Execution
Use `hiker gpu-run -o $PWD/../state/logs/run.log --timeout 1800 <cmd>`.

## Profiling
Run `ncu`, `run-iket`, and `nsys` into `../state/profiles/`.
"""


def _ref(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _make_fake_hiker_repo(
    root: Path,
    *,
    empty_skill: bool = False,
    multi_gpu_patch: bool = False,
    extra_ro_patch: bool = False,
    non_root_patch: bool = False,
) -> Path:
    (root / "src" / "hiker" / "bench" / "adapters" / "sol_execbench").mkdir(parents=True, exist_ok=True)
    (root / "src" / "hiker" / "gpu_runner").mkdir(parents=True, exist_ok=True)
    (root / "src" / "hiker" / "infra").mkdir(parents=True, exist_ok=True)
    (root / "infra").mkdir(parents=True, exist_ok=True)
    (root / "infra" / "claude-settings.json").write_text('{"env": {}}\n')

    custom_op_src = "def required_gpus(problem_dir):\n    return 1\n" if multi_gpu_patch else "# upstream\n"
    (root / "src" / "hiker" / "bench" / "adapters" / "sol_execbench" / "custom_op.py").write_text(custom_op_src)

    runner_src = "HIKER_EXTRA_RO_MOUNTS = 'x'\n" if extra_ro_patch else "# upstream\n"
    (root / "src" / "hiker" / "gpu_runner" / "runner.py").write_text(runner_src)

    container_src = "HIKER_CONTAINER_USER = '1000:1000'\n" if non_root_patch else "# upstream\n"
    (root / "src" / "hiker" / "infra" / "container.py").write_text(container_src)

    kw = root / "skills" / "KernelWiki"
    kw.mkdir(parents=True, exist_ok=True)
    if not empty_skill:
        (kw / "SKILL.md").write_text("# KernelWiki\nBlackwell tcgen05 guide.\n")
    return root


class ThreeDocArchitectureTests(unittest.TestCase):
    def test_device_doc_and_additional_doc_config_pinning_and_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            dev_md = td / "DEVICE.md"
            dev_md.write_text(VALID_DEVICE_MD)
            add_default = td / "ADDITIONAL.md"
            add_default.write_text("# User Hints\nPrefer pure CuTe-DSL.\n")
            add_moe = td / "moe-hints.md"
            add_moe.write_text("## Attempt Topics\n- `front-gemm`: fuse front GEMM\n- `experts`: MXFP4 MMA\n")

            cfg_in = demo_config()
            cfg_in["parallel"] = cfg_in["parallel"][:1]
            cfg_in["budget"]["rounds"] = 1
            cfg_in["gpu_pool"] = {"ids": [0, 1, 2, 3], "reservation_dir": str(td / "locks")}
            cfg_in["cell"].pop("agents_template", None)
            cfg_in["cell"]["device_doc"] = str(dev_md)
            cfg_in["cell"]["additional_doc"] = {"default": str(add_default), "block:moe": str(add_moe)}
            cfg_path = td / "campaign.json"
            write_json(cfg_path, cfg_in)

            cfg = load_config(cfg_path)
            self.assertEqual(check_cell_templates(cfg), [])

            # DEVICE.md is pinned in run identity; ADDITIONAL.md is intentionally NOT pinned.
            pinned = referenced_files(cfg)
            self.assertIn(str(dev_md.resolve()), pinned)
            self.assertNotIn(str(add_default.resolve()), pinned)
            self.assertNotIn(str(add_moe.resolve()), pinned)

            # Missing Profiling section in DEVICE.md is caught by check_cell_templates & preflight_cell.
            bad_dev = td / "BAD_DEVICE.md"
            bad_dev.write_text("# Device\n\n## Environment\nB300\n\n## GPU\nhiker\n")
            bad_cfg = json.loads(json.dumps(cfg))
            bad_cfg["cell"]["device_doc"] = str(bad_dev)
            probs = check_cell_templates(bad_cfg)
            self.assertTrue(any("Profiling" in p for p in probs), probs)

            cell_dir = td / "cell"
            cell_dir.mkdir()
            (cell_dir / "TASK.md").write_text(VALID_TASK_MD)
            (cell_dir / "DEVICE.md").write_text(bad_dev.read_text())
            with self.assertRaisesRegex(ValueError, "Profiling"):
                preflight_cell(cell_dir, cfg["cell"]["preflight"])

            # Valid DEVICE.md passes preflight.
            (cell_dir / "DEVICE.md").write_text(VALID_DEVICE_MD)
            preflight_cell(cell_dir, cfg["cell"]["preflight"])

    def test_three_doc_task_contract_validation_and_end_to_end_mock_controller(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            dev_md = td / "DEVICE.md"
            dev_md.write_text(VALID_DEVICE_MD)
            cfg_in = demo_config()
            cfg_in["parallel"] = cfg_in["parallel"][:1]
            cfg_in["budget"]["rounds"] = 1
            cfg_in["gpu_pool"] = {"ids": [0, 1, 2, 3], "reservation_dir": str(td / "locks")}
            cfg_in["cell"].pop("agents_template", None)
            cfg_in["cell"]["device_doc"] = str(dev_md)
            cfg_path = td / "campaign.json"
            write_json(cfg_path, cfg_in)

            run_dir = td / "run"
            report = Controller(load_config(cfg_path), run_dir, True, MockBackend()).run()
            self.assertEqual(report["status"], "complete")

            # Verify capture produced additional_md + additional_slots (no legacy agents_md needed).
            cap_attempt = max((run_dir / "jobs" / "layout-a.r0.capture").glob("attempt-*"))
            cap_res = json.loads((cap_attempt / "result.json").read_text())
            moe_contract = cap_res["task_contracts"]["block:moe"][0]
            self.assertIn("additional_md", moe_contract)
            self.assertIn("additional_slots", moe_contract)
            self.assertNotIn("agents_md", moe_contract)

            # Missing both additional_md and additional_slots fails strict 3-doc contract validation.
            bad_contract = json.loads(json.dumps(moe_contract))
            bad_contract.pop("additional_md")
            bad_contract.pop("additional_slots")
            cap_req = json.loads((cap_attempt / "request.json").read_text())
            with self.assertRaisesRegex(ValueError, "additional_md"):
                validate_task_contract(bad_contract, "block:moe", cap_req, cap_attempt)

    def test_campaign_delivers_three_docs_and_routes_dynamic_guidance_to_additional_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            run_root = td / "exp-run"
            attempt = run_root / "jobs" / "tp4.r1.block.moe" / "attempt-1"
            attempt.mkdir(parents=True)

            task_md = td / "E2E-moe-TASK.md"
            task_md.write_text(VALID_TASK_MD)
            dev_md = td / "DEVICE.md"
            dev_md.write_text(VALID_DEVICE_MD)
            static_add = td / "static-add.md"
            static_add.write_text("## Static Hints\nFuse router and quant.\n")
            block_add = td / "moe-add.md"
            block_add.write_text("## Attempt Topics\n- `front-gemm`: front projection\n- `experts`: routed MXFP4\n")
            (run_root / "additional_override.md").write_text("## Live Override\nTry persistent schedule.\n")

            req = {
                "run_id": "r1",
                "job_id": "tp4.r1.block.moe",
                "attempt_id": 1,
                "config_id": "c1",
                "stage": "block",
                "block_id": "moe",
                "request_path": str(attempt / "request.json"),
                "output_path": str(attempt / "result.json"),
                "optimizer_workspace": str(td),
                "optimizer_python": sys.executable,
                "correctness_mode": "semantic",
                "review_feedback": {"reason": "High stall on experts", "next_focus": ["experts"]},
                "task_contracts": [
                    {
                        "task_id": "E2E/moe",
                        "benchmarks_sha": "a" * 64,
                        "workload_ids": ["w1"],
                        "task_md": _ref(task_md),
                        "additional_slots": {
                            "task_id": "E2E/moe",
                            "profile_focus": "Profile bs=1 and bs=48 with NCU.",
                            "attempt_topics": "front-gemm, routing, experts",
                            "workload_provenance": "Real steady-state decode dumps.",
                            "keep_threshold": "0.5%",
                        },
                    }
                ],
                "seeds": [],
                "skills": {"entries": []},
                "config": {
                    "workflow": "staged",
                    "gates": {"correctness_mode": "semantic"},
                    "optimizer": {"kind": "hiker", "repo": str(td)},
                    "gpu_pool": {"lock_dirs": []},
                    "cell": {
                        "device_doc": str(dev_md),
                        "additional_doc": {"default": str(static_add), "block:moe": str(block_add)},
                        "preflight": {
                            "task_sections": ["Objective", "Scoring", "Start", "Contract", "Rules", "Correctness", "Workloads", "Engine"],
                            "required_device_sections": ["Environment", "GPU", "Profiling"],
                            "forbidden_patterns": [],
                            "required_skills": [],
                        },
                        "driver": {
                            "agent_dir": "hiker-run/e2e",
                            "hours": {"block": 2.0, "layer": 2.0},
                            "launch": [sys.executable, "-c", "pass"],
                            "result": {"kind": "hiker_ledger", "run_dir": "hiker-run"},
                        },
                    },
                },
            }

            camp = Campaign(req, threading.Event(), tick_s=0.1)
            camp.prepare()

            # TASK.md and DEVICE.md remain pure copies without dynamic controller blocks.
            self.assertEqual((camp.agent_dir / "TASK.md").read_text(), VALID_TASK_MD)
            self.assertEqual((camp.agent_dir / "DEVICE.md").read_text(), VALID_DEVICE_MD)

            # ADDITIONAL.md receives task slots + static default + block-specific + live override + dynamic blocks.
            add_text = (camp.agent_dir / "ADDITIONAL.md").read_text()
            self.assertIn("Profile bs=1 and bs=48 with NCU.", add_text)
            self.assertIn("Fuse router and quant.", add_text)
            self.assertIn("front-gemm", add_text)
            self.assertIn("Try persistent schedule.", add_text)
            self.assertIn("Correctness Policy (Semantic Mode)", add_text)
            self.assertIn("Stage Review Feedback", add_text)
            self.assertIn("Forward-Compute-Only Scope", add_text)

            # AGENTS.md is a concise pointer to the 3 docs (not polluted with dynamic blocks).
            agents_text = (camp.agent_dir / "AGENTS.md").read_text()
            self.assertIn("TASK.md", agents_text)
            self.assertIn("DEVICE.md", agents_text)
            self.assertIn("ADDITIONAL.md", agents_text)
            self.assertNotIn("Stage Review Feedback", agents_text)

            # parse_attempt_topics extracts structured topics cleanly.
            topics = dict(parse_attempt_topics(add_text))
            self.assertIn("front-gemm", topics)
            self.assertIn("experts", topics)

    def test_render_additional_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            slots_p = td / "slots.json"
            out_p = td / "ADDITIONAL.md"
            slots_p.write_text(
                json.dumps(
                    {
                        "task_id": "Custom/k3moe",
                        "profile_focus": "Inspect TMEM occupancy and L2 hit rate.",
                        "attempt_topics": "front-gemm, quant, experts",
                        "keep_threshold": "0.5%",
                    }
                )
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["render-additional", str(slots_p), "--out", str(out_p)])
            self.assertEqual(rc, 0)
            txt = out_p.read_text()
            self.assertIn("Custom/k3moe", txt)
            self.assertIn("## Profiling Focus", txt)
            self.assertIn("## Attempt Topics", txt)


class HikerFlowAndPreflightTests(unittest.TestCase):
    def test_hiker_cell_generates_flow_skips_seed_eval_with_timings_csv_and_audits_skills(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            hiker_repo = _make_fake_hiker_repo(td / "EvoKernel")
            op_dir = hiker_repo / "ops" / "Custom" / "my_moe"
            op_dir.mkdir(parents=True)
            (op_dir / "definition.json").write_text(json.dumps({"name": "my_moe", "description": "MoE"}))
            (op_dir / "workload.jsonl").write_text(
                '{"uuid": "bs1", "axes": {"bs": 1}}\n{"uuid": "bs48", "axes": {"bs": 48}}\n'
            )
            (op_dir / "timings.csv").write_text("workload,baseline_ms,sol_ms\n1,0.12,\n2,0.35,\n")

            cell_root = td / "cell"
            e2e_dir = cell_root / "hiker-run" / "e2e"
            e2e_dir.mkdir(parents=True)
            (e2e_dir / "TASK.md").write_text(VALID_TASK_MD)
            (e2e_dir / "DEVICE.md").write_text(VALID_DEVICE_MD)
            (e2e_dir / "ADDITIONAL.md").write_text(
                render_additional_md(
                    "Custom/my_moe",
                    profile_focus="Profile bs=1 and bs=48 with NCU.",
                    attempt_topics="- `front-gemm`: merged front GEMM\n- `experts`: routed MXFP4 experts",
                )
            )

            # Create a valid frozen cell skill manifest.
            skill_src = td / "skills_src" / "hiker-e2e"
            skill_src.mkdir(parents=True)
            (skill_src / "SKILL.md").write_text("# hiker-e2e\nUse EvoKernel.\n")
            manifest_p = td / "skills.json"
            manifest_p.write_text(
                json.dumps({"entries": [{"id": "hiker-e2e", "path": str(skill_src), "entrypoint": "SKILL.md"}]})
            )

            run_yaml_in = td / "run.yaml.in"
            run_yaml_in.write_text(
                "select:\n  operators: [{task}]\n  budget: {budget}\n"
                "flow:\n  name: ralph_loop\n  max_round_secs: 3600\n"
                "gpu: {gpus: {gpus_list}}\n"
                "seed_eval: true\n"
            )
            secrets = td / "secrets.env"
            secrets.write_text("HIKER_API_KEY=dummy\n")

            bench_assets = td / "bench_assets"
            bench_assets.mkdir()

            rc = hiker_cell.main(
                [
                    "--cell", str(cell_root),
                    "--hiker", str(hiker_repo),
                    "--task", "Custom/my_moe",
                    "--gpus", "0",
                    "--seconds", "7200",
                    "--run-yaml", str(run_yaml_in),
                    "--secrets", str(secrets),
                    "--skills-manifest", str(manifest_p),
                    "--bench-assets", str(bench_assets),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)

            run_dir = cell_root / "hiker-run"
            run_yaml = (run_dir / "run.yaml").read_text()
            self.assertIn("  dir: flow", run_yaml)
            self.assertIn("seed_eval: false", run_yaml)

            flow_py = (run_dir / "flow" / "flow.py").read_text()
            round_md = (run_dir / "flow" / "prompts" / "round.md").read_text()
            self.assertIn("TASK.md", round_md)
            self.assertIn("DEVICE.md", round_md)
            self.assertIn("ADDITIONAL.md", round_md)
            self.assertIn("hiker gpu-run -o", round_md)
            self.assertIn("front-gemm", flow_py)
            self.assertIn("experts", flow_py)
            # Generated flow.py must be valid Python syntax.
            compile(flow_py, str(run_dir / "flow" / "flow.py"), "exec")

            meta = json.loads((run_dir / "e2e-cell.json").read_text())
            self.assertTrue(meta["timings_csv_complete"])
            self.assertTrue(meta["seed_eval_disabled"])
            self.assertEqual(meta["flow"]["topics"], ["front-gemm", "experts", "measurement"])
            self.assertEqual(meta["staged_skill_stats"][0]["id"], "hiker-e2e")
            self.assertGreater(meta["staged_skill_stats"][0]["total_bytes"], 0)
            self.assertEqual(meta["hiker_skill_stats"][0]["id"], "KernelWiki")
            self.assertTrue(meta["hiker_skill_stats"][0]["has_skill_md"])

    def test_hiker_preflight_catches_empty_submodules_and_missing_patches(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 1. Empty skill directory under <hiker>/skills/ (uninitialized submodule) -> fail fast.
            bad_hiker = _make_fake_hiker_repo(td / "hiker-empty-skill", empty_skill=True)
            probs = check_hiker_repo_capabilities(bad_hiker, check_skills=True)
            self.assertTrue(any("KernelWiki" in p and "submodule" in p for p in probs), probs)

            # 2. Unpatched Hiker passes single-GPU check, but fails multi-GPU / extra-ro / non-root probes.
            unpatched = _make_fake_hiker_repo(td / "hiker-unpatched", empty_skill=False)
            self.assertEqual(check_hiker_repo_capabilities(unpatched), [])
            probs_all = check_hiker_repo_capabilities(
                unpatched,
                require_multi_gpu=True,
                require_extra_ro_mounts=True,
                require_non_root=True,
            )
            self.assertEqual(len(probs_all), 3, probs_all)
            self.assertTrue(any("0001-multi-gpu-and-eval-env.patch" in p for p in probs_all))
            self.assertTrue(any("HIKER_EXTRA_RO_MOUNTS" in p for p in probs_all))
            self.assertTrue(any("0002-non-root-container-user-and-snapshot-copytree.patch" in p for p in probs_all))

            # 3. Patched Hiker passes all capability probes.
            patched = _make_fake_hiker_repo(
                td / "hiker-patched",
                empty_skill=False,
                multi_gpu_patch=True,
                extra_ro_patch=True,
                non_root_patch=True,
            )
            self.assertEqual(
                check_hiker_repo_capabilities(
                    patched,
                    require_multi_gpu=True,
                    require_extra_ro_mounts=True,
                    require_non_root=True,
                ),
                [],
            )

            # 4. hiker_cell.main refuses to launch an unpatched checkout for a multi-GPU op.
            op_dir = unpatched / "ops" / "E2E" / "layer"
            op_dir.mkdir(parents=True)
            (op_dir / "definition.json").write_text(json.dumps({"name": "layer", "gpus": 8}))
            run_yaml_in = td / "run.yaml.in"
            run_yaml_in.write_text("select:\n  operators: [{task}]\n  budget: {budget}\nflow:\n  name: ralph_loop\n")
            with self.assertRaisesRegex(ValueError, "0001-multi-gpu-and-eval-env.patch"):
                hiker_cell.main(
                    [
                        "--cell", str(td / "cell-mgpu"),
                        "--hiker", str(unpatched),
                        "--task", "E2E/layer",
                        "--gpus", "0,1,2,3,4,5,6,7",
                        "--seconds", "3600",
                        "--run-yaml", str(run_yaml_in),
                        "--dry-run",
                    ]
                )

            # 5. preflight_cell catches empty required skill directories.
            cell_dir = td / "cell-empty-skill"
            (cell_dir / ".e2etool-skills" / "KernelWiki").mkdir(parents=True)
            (cell_dir / "TASK.md").write_text(VALID_TASK_MD)
            with self.assertRaisesRegex(ValueError, "empty directory"):
                preflight_cell(cell_dir, {"task_sections": ["Objective"], "required_skills": ["KernelWiki"]})


if __name__ == "__main__":
    unittest.main()
