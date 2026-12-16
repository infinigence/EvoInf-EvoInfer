"""Unit tests for two-level autonomy, adaptive cell budgets, multi-round carryover, and skill staging."""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "tests"))

from e2e_harness import accept, agent, cell_campaign, cell_skills, cli, config, engine, skills
from e2e_harness.cell_campaign import Campaign, DONE_SLACK_S
from e2e_harness.evidence import compare
from e2e_harness.mock import MockBackend, demo_config
from test_accept import STUB_SERVER, fabricate, run_main, site_config


def init_git_repo(path: Path, files: dict[str, str], msg: str = "init") -> str:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    for rel, content in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@local",
            "commit",
            "-q",
            "-m",
            msg,
        ],
        check=True,
    )
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def commit_file(path: Path, rel: str, content: str, msg: str = "update") -> str:
    target = path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    subprocess.run(["git", "-C", str(path), "add", rel], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@local",
            "commit",
            "-q",
            "-m",
            msg,
        ],
        check=True,
    )
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def minimal_cell_request(tmp: Path, driver_overrides: dict, stage: str = "block"):
    task_md = tmp / "TASK.md"
    task_md.write_text(
        "# task-1\n\n"
        "## Objective\nTest.\n\n## Scoring\nTest.\n\n## Start\nTest.\n\n"
        "## Contract\nTest.\n\n## Rules\nTest.\n\n## Correctness\nTest.\n\n"
        "## Workloads\nTest.\n\n## Engine\nTest.\n"
    )
    agents_md = tmp / "AGENTS.md"
    agents_md.write_text("# Agents\n")
    attempt = tmp / "attempt-1"
    attempt.mkdir(parents=True, exist_ok=True)
    base_driver = {
        "hours": {"block": 1.0, "layer": 1.0},
        "setup_seconds": 60,
        "launch": [sys.executable, "-c", "import time; time.sleep(0.05)"],
        "result": {
            "kind": "command",
            "argv": [
                sys.executable,
                "-c",
                "import json, pathlib, sys; "
                "p = pathlib.Path(sys.argv[1]); "
                "exp = p.parent / 'export.txt'; exp.write_text('ok'); "
                "import hashlib; h = hashlib.sha256(exp.read_bytes()).hexdigest(); "
                "p.write_text(json.dumps({'kernel_exports': [{'path': str(exp), 'sha256': h}], "
                "'best': {'submission_id': 's1', 'all_geomean': 0.9}, 'seed_ref_seen': sys.argv[2]}))",
                "{output}",
                "{seed_ref}",
            ],
        },
    }
    base_driver.update(driver_overrides)
    cfg = {
        "optimizer": {"kind": "generic", "repo": str(tmp)},
        "gpu_pool": {"ids": [0], "lock_dirs": []},
        "cell": {
            "agents_template": str(agents_md),
            "preflight": {"task_sections": ["Objective"], "forbidden_patterns": [], "required_skills": []},
            "driver": base_driver,
        },
    }
    req = {
        "run_id": "r1",
        "job_id": "lay.r1.block.a",
        "attempt_id": "a1",
        "config_id": "c1",
        "stage": stage,
        "request_path": str(attempt / "request.json"),
        "output_path": str(attempt / "result.json"),
        "optimizer_workspace": str(tmp),
        "workspace": str(tmp),
        "baseline_workspace": str(tmp),
        "gpu_ids": [0],
        "task_contracts": [
            {
                "task_id": "task-1",
                "task_md": {"path": str(task_md), "sha256": "0" * 64},
                "agents_md": {"path": str(agents_md), "sha256": "0" * 64},
            }
        ],
        "config": cfg,
    }
    return req


class V5CellAndConfigFixesTests(unittest.TestCase):
    def test_seed_ref_recorded_and_exposed_in_values(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            seed_repo = tmp / "seed_repo"
            base_sha = init_git_repo(seed_repo, {"a.txt": "v1\n", "old/note.md": "stale\n"})
            req = minimal_cell_request(
                tmp,
                {
                    "seed": {"source": str(seed_repo), "ref": base_sha, "drop": ["old/note.md"]},
                    "files": {"rendered.txt": "ref={seed_ref} base={seed_base_ref}\n"},
                },
            )
            camp = Campaign(req, threading.Event(), tick_s=0.05)
            camp.prepare()
            recorded = (camp.root / ".seed-ref").read_text().strip()
            self.assertNotEqual(recorded, base_sha)  # drop commit advanced HEAD
            rendered = (camp.root / "rendered.txt").read_text().strip()
            self.assertEqual(rendered, f"ref={recorded} base={base_sha}")
            collected = camp.collect()
            self.assertEqual(collected["seed_ref_seen"], recorded)

    def test_unfilled_placeholder_rejected_in_render_and_cli_check(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            req = minimal_cell_request(
                tmp,
                {
                    "agents": {"lead": "model-x"},
                    "files": {"launch.sh": "echo {agent.lead} {agent.missing_role}\n"},
                },
            )
            camp = Campaign(req, threading.Event(), tick_s=0.05)
            with self.assertRaisesRegex(ValueError, "unfilled placeholders"):
                camp.prepare()

            # Also verify `run.py check` catches unknown placeholders before starting
            cfg_dict = demo_config()
            cfg_dict["agent"]["argv"] = [sys.executable, "-c", "pass", "{prompt}"]
            cfg_dict["cell"]["driver"]["agents"] = {"lead": "model-x"}
            cfg_dict["cell"]["driver"]["files"] = {"launch.sh": "echo {agent.bad_role}\n"}
            cfg_path = tmp / "cfg.json"
            cfg_path.write_text(json.dumps(cfg_dict))
            with self.assertRaisesRegex(ValueError, "unknown \\{agent.bad_role\\}"):
                cli.main(["check", str(cfg_path)])

    def test_validate_argv_fails_fast_in_prepare(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            req = minimal_cell_request(
                tmp,
                {
                    "validate_argv": [sys.executable, "-c", "import sys; sys.stderr.write('bad spec'); sys.exit(2)"],
                },
            )
            camp = Campaign(req, threading.Event(), tick_s=0.05)
            with self.assertRaisesRegex(ValueError, "validate_argv failed"):
                camp.prepare()

    def test_per_case_max_accept_len_shift(self):
        gates = config.normalize_gates(
            {
                **config.DEFAULT_GATES,
                "speed_metric": "round_ms",
                "max_accept_len_shift": {"bs1-ctx1k": 0.01, "default": 0.06},
            }
        )

        def make_sample(rm, al):
            return {
                "output_tokens": 100,
                "elapsed_s": 1.0,
                "throughput": 100.0,
                "ttft_p99_ms": 10.0,
                "tpot_p99_ms": 5.0,
                "peak_memory_gb": 10.0,
                "error_rate": 0.0,
                "fallback_rate": 0.0,
                "route_hits": 1,
                "round_ms": rm,
                "accept_len": al,
            }

        # ctx1k within 1% (0.995) and ctx100k within 6% (0.95) -> PASS
        res_ok = {
            "measurements": [
                {
                    "case_id": "bs1-ctx1k",
                    "quality_passed": True,
                    "baseline_samples": [make_sample(10.0, 3.0)] * 3,
                    "candidate_samples": [make_sample(9.0, 2.985)] * 3,
                },
                {
                    "case_id": "bs1-ctx100k",
                    "quality_passed": True,
                    "baseline_samples": [make_sample(10.0, 2.5)] * 3,
                    "candidate_samples": [make_sample(9.0, 2.375)] * 3,
                },
            ]
        }
        self.assertTrue(compare(res_ok, gates)["accepted"])

        # ctx1k drops 2% (0.98) -> FAIL under 0.01 tight tolerance
        res_bad = {
            "measurements": [
                {
                    "case_id": "bs1-ctx1k",
                    "quality_passed": True,
                    "baseline_samples": [make_sample(10.0, 3.0)] * 3,
                    "candidate_samples": [make_sample(9.0, 2.94)] * 3,
                }
            ]
        }
        dec = compare(res_bad, gates)
        self.assertFalse(dec["accepted"])
        self.assertTrue(any("outside 1 +/- 0.01" in r for r in dec["reasons"]))

    def test_accept_resolves_relative_repos_and_writes_decision_and_judge_model(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "stub_server.py").write_text(STUB_SERVER)
            rel_a = root / "trees" / "a"
            rel_b = root / "trees" / "b"
            rel_a.mkdir(parents=True)
            rel_b.mkdir(parents=True)
            cache_dir = root / "cache" / "A"
            cache_dir.mkdir(parents=True)
            stale = cache_dir / "stale.bin"
            stale.write_text("old")
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            cfg = site_config(
                server={
                    "start_argv": [
                        sys.executable,
                        str(root / "stub_server.py"),
                        "{port}",
                        str(root / "requests.jsonl"),
                        "{repo}",
                    ],
                    "stop_argv": [sys.executable, "-c", "pass"],
                    "port": port,
                    "ready_timeout_s": 30,
                    "arm_dirs": [str(root / "cache" / "{arm}")],
                },
                memory={"argv": [sys.executable, "-c", "print(1024); print(3072)"]},
            )
            fabricate(root, site=cfg)
            out = root / "out"
            res_json = root / "harness-result.json"
            old_cwd = os.getcwd()
            os.chdir(root)
            try:
                rc, printed = run_main(
                    [
                        "--site",
                        str(root / "site.json"),
                        "--suite",
                        "fast",
                        "--baseline-repo",
                        "trees/a",
                        "--candidate-repo",
                        "trees/b",
                        "--out",
                        str(out),
                        "--write-result",
                        str(res_json),
                        "--clean-arm-cache",
                    ]
                )
            finally:
                os.chdir(old_cwd)
            self.assertIn(rc, (0, 2), printed)
            a1 = json.loads((out / "raw" / "A1.json").read_text())
            b1 = json.loads((out / "raw" / "B1.json").read_text())
            self.assertEqual(a1["repo"], str(rel_a.resolve()))
            self.assertEqual(b1["repo"], str(rel_b.resolve()))
            self.assertFalse(stale.exists())
            hr = json.loads(res_json.read_text())
            self.assertIn("decision", hr)
            self.assertIn("agent_models", hr)
            self.assertIn("judge", hr["agent_models"])


class V5AdaptiveCellTests(unittest.TestCase):
    def test_adaptive_early_stop_min_hours_guard_and_floor_proven(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            req = minimal_cell_request(
                tmp,
                {
                    "finish_on": "adaptive",
                    "min_hours": 1.0,
                    "hours": {"block": 4.0, "layer": 4.0},
                },
            )
            camp = Campaign(req, threading.Event(), tick_s=0.05)
            camp.prepare()
            # Ensure AGENTS.md got the adaptive protocol section
            self.assertIn("Autonomous Stop / Continue Protocol", (camp.agent_dir / "AGENTS.md").read_text())

            now = time.time()
            dl = camp.deadline()
            dec_path = camp.decision_path()
            dec_path.parent.mkdir(parents=True, exist_ok=True)

            # 1) Stop before min_hours without floor_proven -> rejected
            dec_path.write_text(json.dumps({"action": "stop", "reason": "done", "evidence": "measured"}))
            act, _ = camp.adaptive_check(now + 60, dl)
            self.assertIsNone(act)
            self.assertFalse(dec_path.exists())
            self.assertTrue(list(dec_path.parent.glob("stop_decision.json.rejected-*")))

            # 2) Stop before min_hours WITH floor_proven=True -> accepted
            dec_path.write_text(
                json.dumps(
                    {
                        "action": "stop",
                        "reason": "at HBM bandwidth floor",
                        "evidence": "7.8 TB/s vs 8.0 TB/s peak",
                        "floor_proven": True,
                    }
                )
            )
            act, detail = camp.adaptive_check(now + 60, dl)
            self.assertEqual(act, "stop")
            self.assertEqual(detail["trigger"], "agent_stop")
            self.assertTrue(detail["floor_proven"])

            # 3) Stop after min_hours without floor_proven -> accepted
            dec_path.write_text(
                json.dumps({"action": "stop", "reason": "diminishing returns", "evidence": "5 attempts <0.2%"})
            )
            act, detail = camp.adaptive_check(now + 4000, dl)
            self.assertEqual(act, "stop")
            self.assertEqual(detail["trigger"], "agent_stop")

    def test_adaptive_bounded_extension_and_plateau_stop(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            seed_repo = tmp / "seed_repo"
            init_git_repo(seed_repo, {"k.py": "v0\n"})
            req = minimal_cell_request(
                tmp,
                {
                    "seed": {"source": str(seed_repo)},
                    "finish_on": "adaptive",
                    "hours": {"block": 2.0, "layer": 2.0},
                    "min_hours": 0.5,
                    "max_hours": 4.0,
                    "extend_step_hours": 1.0,
                    "plateau_minutes": 30.0,
                    "momentum_minutes": 20.0,
                },
            )
            camp = Campaign(req, threading.Event(), tick_s=0.05)
            camp.prepare()
            started = camp.started_at()
            dl = started + 2 * 3600

            # Agent requests extension near deadline -> extended by 1h (capped at max_hours)
            dec_path = camp.decision_path()
            dec_path.parent.mkdir(parents=True, exist_ok=True)
            dec_path.write_text(
                json.dumps({"action": "extend", "reason": "fusion promising", "evidence": "-4% draft"})
            )
            act, detail = camp.adaptive_check(dl - (DONE_SLACK_S - 10), dl)
            self.assertEqual(act, "extend")
            self.assertEqual(detail["trigger"], "agent_extend")
            self.assertEqual(detail["to_deadline"], int(dl + 3600))
            self.assertFalse(dec_path.exists())

            # Commit momentum near new deadline -> auto-extends up to max_hours
            commit_file(camp.root, "k.py", "v1\n", "kept opt")
            now_commit = time.time()
            # Pretend started was 3h ago and deadline is now + 100s
            (camp.root / ".started_at").write_text(str(int(now_commit - 3 * 3600)))
            act2, detail2 = camp.adaptive_check(now_commit + 60, now_commit + 100)
            self.assertEqual(act2, "extend")
            self.assertEqual(detail2["trigger"], "commit_momentum")
            self.assertLessEqual(detail2["to_deadline"], int(now_commit - 3 * 3600 + 4 * 3600))

            # Plateau after 45 min with no commit -> plateau stop
            act3, detail3 = camp.adaptive_check(now_commit + 45 * 60, now_commit + 3 * 3600)
            self.assertEqual(act3, "plateau")
            self.assertEqual(detail3["trigger"], "plateau")

            # Recent continue decision suppresses plateau stop
            dec_path.write_text(json.dumps({"action": "continue", "reason": "running bench", "evidence": "in flight"}))
            os.utime(dec_path, (now_commit + 44 * 60, now_commit + 44 * 60))
            act4, _ = camp.adaptive_check(now_commit + 45 * 60, now_commit + 3 * 3600)
            self.assertIsNone(act4)


class V5AutonomousCampaignAndEngineTests(unittest.TestCase):
    def test_autonomous_multi_round_continue_stop_and_auto_full(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = demo_config()
            cfg["parallel"] = [cfg["parallel"][0]]
            cfg["budget"].update(
                round_policy="autonomous",
                rounds=1,
                max_rounds=4,
                min_round_speedup=1.01,
                auto_full=True,
                wall_seconds=3600,
            )
            cfg["simulate_fast_e2e"] = True
            cfg["simulate_round2_pass"] = True
            cfg["simulate_decisions"] = {"1": "continue", "2": "stop"}
            cfg_path = tmp / "cfg.json"
            cfg_path.write_text(json.dumps(cfg))
            loaded = config.load_config(cfg_path)
            run_dir = tmp / "run"
            report = engine.Controller(loaded, run_dir, True, MockBackend()).run()
            self.assertEqual(report["status"], "complete")
            jobs = set(report["jobs"].keys())
            self.assertIn("layout-a.r1.decide", jobs)
            self.assertIn("layout-a.r2.e2e", jobs)
            self.assertIn("layout-a.r2.decide", jobs)
            self.assertNotIn("layout-a.r3.e2e", jobs)
            self.assertIn("layout-a.r2.e2e_full", jobs)
            winner = report["winners"]["layout-a"]
            self.assertEqual(winner["job"], "layout-a.r2.e2e_full")
            self.assertTrue(winner["final"])
            self.assertGreater(winner["speedup"], 1.17)
            # Round 2 request carried round 1's decision
            r2_req = json.loads((run_dir / "jobs" / "layout-a.r2.layer" / "attempt-1" / "request.json").read_text())
            self.assertEqual(r2_req["prior_round_decision"]["decision"], "continue")

    def test_autonomous_stops_after_consecutive_rejects(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = demo_config()
            cfg["parallel"] = [cfg["parallel"][0]]
            cfg["budget"].update(
                round_policy="autonomous",
                rounds=1,
                max_rounds=3,
                max_consecutive_rejects=1,
                auto_full=True,
            )
            cfg["simulate_decisions"] = {"1": "continue", "2": "continue"}
            # Round 2 fails quality by default in MockBackend -> stops after r2 without r2.decide or r3
            cfg_path = tmp / "cfg.json"
            cfg_path.write_text(json.dumps(cfg))
            loaded = config.load_config(cfg_path)
            run_dir = tmp / "run"
            report = engine.Controller(loaded, run_dir, True, MockBackend()).run()
            self.assertEqual(report["status"], "complete")
            jobs = set(report["jobs"].keys())
            self.assertIn("layout-a.r2.e2e", jobs)
            self.assertNotIn("layout-a.r2.decide", jobs)
            self.assertNotIn("layout-a.r3.e2e", jobs)

    def test_stage_command_preserves_judge_model_without_false_agent_stamp(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = demo_config()
            cfg["parallel"] = [cfg["parallel"][0]]
            cfg["budget"]["rounds"] = 1
            cfg["agent"] = {
                "argv": ["cpu-fixture-agent", "--model", "{agent_model}", "{prompt}"],
                "model_by_stage": {"default": "primary-llm"},
                "stage_commands": {"e2e": ["custom-accept-script", "--request", "{request}"]},
            }
            cfg_path = tmp / "cfg.json"
            cfg_path.write_text(json.dumps(cfg))
            loaded = config.load_config(cfg_path)

            class JudgeMockBackend(MockBackend):
                def execute(self, req, stop, fds):
                    super().execute(req, stop, fds)
                    if req["stage"] == "e2e":
                        p = Path(req["output_path"])
                        d = json.loads(p.read_text())
                        d["agent_models"] = {"judge": "judge-llm"}
                        p.write_text(json.dumps(d))

            run_dir = tmp / "run"
            report = engine.Controller(loaded, run_dir, True, JudgeMockBackend()).run()
            self.assertEqual(report["status"], "complete")
            e2e_res = json.loads((run_dir / "jobs" / "layout-a.r1.e2e" / "attempt-1" / "result.json").read_text())
            self.assertEqual(e2e_res["agent_models"], {"judge": "judge-llm"})
            disc_res = json.loads((run_dir / "jobs" / "layout-a.r0.discover" / "attempt-1" / "result.json").read_text())
            self.assertEqual(disc_res["agent_models"], {"agent": "primary-llm"})

    def test_reset_in_place_preserves_cell_and_stop_reason_is_explicit(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = demo_config()
            cfg["parallel"] = [cfg["parallel"][0]]
            cfg["budget"]["rounds"] = 1
            cfg_path = tmp / "cfg.json"
            cfg_path.write_text(json.dumps(cfg))
            loaded = config.load_config(cfg_path)
            run_dir = tmp / "run"

            # Touch STOP before running so jobs cancel with explicit operator reason
            ctrl = engine.Controller(loaded, run_dir, True, MockBackend())
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "STOP").touch()
            report = ctrl.run()
            self.assertEqual(report["jobs"]["layout-a.r0.discover"]["error"], "campaign stopped by operator")

            # Simulate an interrupted cell attempt with committed work
            cell_dir = run_dir / "jobs" / "layout-a.r0.discover" / "attempt-1" / "cell"
            saved_sha = init_git_repo(cell_dir, {"work.txt": "kept-work\n"})
            (cell_dir / ".deadline").write_text(str(int(time.time() - 10)))

            engine.rearm(
                run_dir,
                lambda rows: [k for k, r in rows.items() if r["state"] == "cancelled"],
                in_place=True,
                hours=3.0,
            )
            # Re-run: execute() should move cell into new attempt-1/cell with fresh deadline
            report2 = engine.Controller(loaded, run_dir, True, MockBackend()).run()
            self.assertEqual(report2["status"], "complete")
            resumed_cell = run_dir / "jobs" / "layout-a.r0.discover" / "attempt-1" / "cell"
            self.assertTrue((resumed_cell / "work.txt").is_file())
            self.assertEqual(
                subprocess.check_output(["git", "-C", str(resumed_cell), "rev-parse", "HEAD"], text=True).strip(),
                saved_sha,
            )
            new_dl = float((resumed_cell / ".deadline").read_text())
            self.assertGreater(new_dl, time.time() + 2.5 * 3600)

    def test_multi_round_workspace_chains_from_previous_accepted_winner(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model_repo = tmp / "model"
            opt_repo = tmp / "opt"
            init_git_repo(model_repo, {"m.py": "base\n"})
            init_git_repo(opt_repo, {"o.py": "opt\n"})
            cfg = demo_config()
            cfg["model"]["repo"] = str(model_repo)
            cfg["optimizer"]["repo"] = str(opt_repo)
            cfg["parallel"] = [cfg["parallel"][0]]
            cfg["agent"]["argv"] = [sys.executable, "-c", "pass", "{prompt}"]
            cfg_path = tmp / "cfg.json"
            cfg_path.write_text(json.dumps(cfg))
            loaded = config.load_config(cfg_path)
            run_dir = tmp / "run"
            ctrl = engine.Controller(loaded, run_dir, False, MockBackend())
            # Create discover and r1 integrate workspaces
            disc_ws = tmp / "disc_ws"
            init_git_repo(disc_ws, {"m.py": "base\n", "adapter.py": "1\n"})
            r1_int_ws = tmp / "r1_int_ws"
            r1_sha = init_git_repo(r1_int_ws, {"m.py": "r1_fast\n", "adapter.py": "1\n"})
            r1_e2e_res = tmp / "r1_e2e.json"
            r1_e2e_res.write_text(json.dumps({"decision": {"accepted": True, "speedup": 1.07}}))
            rows = {
                "layout-a.r0.discover": {"state": "passed", "workspace": str(disc_ws)},
                "layout-a.r1.integrate": {"state": "passed", "workspace": str(r1_int_ws)},
                "layout-a.r1.e2e": {"state": "passed", "result_path": str(r1_e2e_res)},
            }
            r2_attempt = tmp / "r2_attempt"
            ws = ctrl.workspace({"layout": "layout-a", "round": 2, "stage": "integrate"}, rows, r2_attempt)
            self.assertEqual(engine.head(ws), r1_sha)
            self.assertEqual((ws / "m.py").read_text(), "r1_fast\n")

    def test_semantic_correctness_mode_gates_prompts_and_cell_agents(self):
        gates = config.normalize_gates(
            {
                **config.DEFAULT_GATES,
                "speed_metric": "round_ms",
                "correctness_mode": "semantic",
            }
        )

        def make_sample(rm, al):
            return {
                "output_tokens": 100,
                "elapsed_s": 1.0,
                "throughput": 100.0,
                "ttft_p99_ms": 10.0,
                "tpot_p99_ms": 5.0,
                "peak_memory_gb": 10.0,
                "error_rate": 0.0,
                "fallback_rate": 0.0,
                "route_hits": 1,
                "round_ms": rm,
                "accept_len": al,
            }

        # Large accept_len drift still passes when quality_passed is True in semantic mode
        res_pass = {
            "measurements": [
                {
                    "case_id": "bs1-short",
                    "quality_passed": True,
                    "baseline_samples": [make_sample(10.0, 3.4)] * 3,
                    "candidate_samples": [make_sample(8.8, 3.0)] * 3,
                }
            ]
        }
        dec_ok = compare(res_pass, gates)
        self.assertTrue(dec_ok["accepted"])
        self.assertEqual(dec_ok["correctness_mode"], "semantic")
        self.assertEqual(
            dec_ok["gates_not_enforced"]["max_accept_len_shift"],
            "disabled in semantic correctness_mode",
        )

        # Semantic quality failure is still strictly rejected
        res_fail = {
            "measurements": [
                {
                    "case_id": "bs1-short",
                    "quality_passed": False,
                    "baseline_samples": [make_sample(10.0, 3.4)] * 3,
                    "candidate_samples": [make_sample(8.8, 3.4)] * 3,
                }
            ]
        }
        dec_bad = compare(res_fail, gates)
        self.assertFalse(dec_bad["accepted"])
        self.assertTrue(any("quality verdict failed" in r for r in dec_bad["reasons"]))

        # Prompt & cell AGENTS.md both receive semantic guidance and review feedback
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            req = minimal_cell_request(tmp, {})
            req["config"]["gates"] = {"correctness_mode": "semantic"}
            req["correctness_mode"] = "semantic"
            req["pass_no"] = 2
            req["review_feedback"] = {
                "decision": "continue",
                "reason": "still 6% headroom in epilogue fusion",
                "estimated_headroom_pct": 6.0,
                "next_focus": ["fuse-epilogue", "mma-accumulation-reorder"],
                "avoid": ["scalar-fallback"],
            }
            camp = Campaign(req, threading.Event(), tick_s=0.05)
            camp.prepare()
            agents_text = (camp.agent_dir / "AGENTS.md").read_text()
            self.assertIn("Correctness Policy (Semantic Mode)", agents_text)
            self.assertIn("Bit-exact (0-ULP) parity is NOT required", agents_text)
            self.assertIn("Stage Review Feedback (Pass 2)", agents_text)
            self.assertIn("fuse-epilogue", agents_text)
            self.assertIn("scalar-fallback", agents_text)

            prompt_cfg = demo_config()
            prompt_cfg.setdefault("gates", {})["correctness_mode"] = "semantic"
            cfg_file = tmp / "p_cfg.json"
            cfg_file.write_text(json.dumps(prompt_cfg))
            loaded_prompt_cfg = config.load_config(cfg_file)
            prompt_req = {
                "stage": "capture",
                "request_path": str(tmp / "req.json"),
                "correctness_mode": "semantic",
                "config": loaded_prompt_cfg,
                "optimizer_result_contract": "",
                "optimizer_instructions": "",
                "hardware_instructions": "",
                "parallel": loaded_prompt_cfg["parallel"][0],
            }
            prompt_text = agent.prompt_for(prompt_req)
            self.assertIn("CORRECTNESS POLICY (correctness_mode=semantic)", prompt_text)

    def test_stage_review_dag_iterates_block_and_layer_before_advancing(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = demo_config()
            cfg["parallel"] = [cfg["parallel"][0]]
            cfg["budget"].update(
                rounds=1,
                stage_review={
                    "block": True,
                    "layer": True,
                    "max_block_passes": 3,
                    "max_layer_passes": 2,
                    "min_headroom_pct": 1.0,
                    "gpus": 0,
                    "profile_roofline": True,
                    "e2e_probe": True,
                    "audit_task_and_cases": True,
                },
            )
            cfg.setdefault("gates", {})["correctness_mode"] = "semantic"
            cfg["simulate_stage_reviews"] = {
                "block.attn.p1": {
                    "decision": "continue",
                    "reason": "attn block can fuse epilogue under semantic mode",
                    "estimated_headroom_pct": 5.5,
                    "next_focus": ["fuse-attn-epilogue"],
                    "avoid": ["naive-split-k"],
                    "roofline_analysis": {
                        "summary": "62% HBM utilization; epilogue memory round-trip avoidable",
                        "utilization_pct": 62.0,
                        "bottleneck": "memory_bandwidth",
                    },
                    "e2e_probe": {
                        "ran": True,
                        "passed": True,
                        "semantic_passed": True,
                        "speedup": 1.03,
                        "patch_applied": True,
                        "notes": "patched E2E probe confirmed semantic pass and +3% gain",
                    },
                    "task_audit": {
                        "task_definition_valid": True,
                        "test_cases_valid": False,
                        "issues": ["long-context shape under-represented in microbench"],
                        "recommendations": ["add long-context workload weight in next pass"],
                    },
                },
                "block.attn.p2": "proceed",
                "block.moe.p1": "proceed",
                "layer.p1": {
                    "decision": "continue",
                    "reason": "layer communication overlap still unexploited",
                    "estimated_headroom_pct": 3.0,
                    "next_focus": ["overlap-collective-epilogue"],
                    "avoid": [],
                },
            }
            cfg_path = tmp / "cfg.json"
            cfg_path.write_text(json.dumps(cfg))
            loaded = config.load_config(cfg_path)
            run_dir = tmp / "run"
            report = engine.Controller(loaded, run_dir, True, MockBackend()).run()

            self.assertEqual(report["status"], "complete")
            jobs = set(report["jobs"].keys())
            # attn ran pass 1 -> review -> pass 2 -> review (proceed); moe stopped after pass 1 review
            self.assertIn("layout-a.r1.review.block.attn", jobs)
            self.assertIn("layout-a.r1.block.attn.p2", jobs)
            self.assertIn("layout-a.r1.review.block.attn.p2", jobs)
            self.assertNotIn("layout-a.r1.block.attn.p3", jobs)
            self.assertIn("layout-a.r1.review.block.moe", jobs)
            self.assertNotIn("layout-a.r1.block.moe.p2", jobs)
            # layer ran pass 1 -> review (continue) -> pass 2 (hit max_layer_passes=2, no review.p2)
            self.assertIn("layout-a.r1.review.layer", jobs)
            self.assertIn("layout-a.r1.layer.p2", jobs)
            self.assertNotIn("layout-a.r1.review.layer.p2", jobs)

            # Verify review leased full world_size GPUs when e2e_probe=True and received task_contracts
            rev_attn_req = json.loads(
                (run_dir / "jobs" / "layout-a.r1.review.block.attn" / "attempt-1" / "request.json").read_text()
            )
            self.assertEqual(len(rev_attn_req["gpu_ids"]), loaded["parallel"][0]["world_size"])
            self.assertTrue(rev_attn_req["task_contracts"])
            self.assertTrue(rev_attn_req["review_context"]["e2e_probe"])
            self.assertTrue(rev_attn_req["review_context"]["profile_roofline"])
            self.assertTrue(rev_attn_req["review_context"]["audit_task_and_cases"])

            # Verify block pass 2 received pass 1 seed + full review_feedback (including roofline/e2e_probe/task_audit)
            attn_p2_req = json.loads(
                (run_dir / "jobs" / "layout-a.r1.block.attn.p2" / "attempt-1" / "request.json").read_text()
            )
            self.assertEqual(attn_p2_req["correctness_mode"], "semantic")
            self.assertEqual(attn_p2_req["pass_no"], 2)
            self.assertEqual([s["source"] for s in attn_p2_req["seeds"]], ["layout-a.r1.block.attn"])
            self.assertEqual(attn_p2_req["review_feedback"]["next_focus"], ["fuse-attn-epilogue"])
            self.assertEqual(attn_p2_req["review_feedback"]["avoid"], ["naive-split-k"])
            self.assertEqual(attn_p2_req["review_feedback"]["roofline_analysis"]["utilization_pct"], 62.0)
            self.assertTrue(attn_p2_req["review_feedback"]["e2e_probe"]["semantic_passed"])
            self.assertFalse(attn_p2_req["review_feedback"]["task_audit"]["test_cases_valid"])

            # Verify layer pass 1 seeded from attn's best pass (p2, higher geomean) + moe pass 1
            layer_p1_req = json.loads(
                (run_dir / "jobs" / "layout-a.r1.layer" / "attempt-1" / "request.json").read_text()
            )
            layer_seed_sources = {s["source"] for s in layer_p1_req["seeds"]}
            self.assertEqual(layer_seed_sources, {"layout-a.r1.block.attn.p2", "layout-a.r1.block.moe"})

            # Verify layer pass 2 seeded from layer pass 1 + received layer review feedback
            layer_p2_req = json.loads(
                (run_dir / "jobs" / "layout-a.r1.layer.p2" / "attempt-1" / "request.json").read_text()
            )
            self.assertIn("layout-a.r1.layer", [s["source"] for s in layer_p2_req["seeds"]])
            self.assertEqual(
                layer_p2_req["review_feedback"]["next_focus"],
                ["overlap-collective-epilogue"],
            )
            # Report recorded all stage reviews (with roofline/e2e_probe/task_audit) and semantic mode
            self.assertIn("layout-a.r1.review.block.attn", report["stage_reviews"])
            self.assertIn("roofline_analysis", report["stage_reviews"]["layout-a.r1.review.block.attn"])
            self.assertIn("e2e_probe", report["stage_reviews"]["layout-a.r1.review.block.attn"])
            self.assertIn("task_audit", report["stage_reviews"]["layout-a.r1.review.block.attn"])
            self.assertIn("layout-a.r1.review.layer", report["stage_reviews"])
            self.assertEqual(report["decisions"]["layout-a.r1.e2e"]["correctness_mode"], "semantic")


class RoundCarryoverAndSkillsRegressionTests(unittest.TestCase):
    def test_cell_skills_ignores_pycache(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = td / "skill_a"
            (src / "scripts").mkdir(parents=True)
            (src / "SKILL.md").write_text("# skill\n")
            (src / "scripts" / "helper.py").write_text("x = 1\n")
            files = skills.skill_tree_files(src)
            manifest = {
                "entries": [{
                    "id": "skill_a",
                    "scope": "cell", "role": "tuning",
                    "path": str(src),
                    "entrypoint": "SKILL.md",
                    "files": files,
                    "sha256": config.digest(files),
                }]
            }
            manifest["sha256"] = config.digest([{k: v for k, v in e.items() if k != "path"} for e in manifest["entries"]])
            # Simulate Python writing __pycache__/*.pyc after snapshot freeze
            (src / "scripts" / "__pycache__").mkdir()
            (src / "scripts" / "__pycache__" / "helper.cpython-310.pyc").write_bytes(b"\x00\x01fake")
            mpath = td / "skills.json"
            mpath.write_text(json.dumps(manifest))
            out_dir = td / "cell"
            out_dir.mkdir()
            installed = cell_skills.install_cell_skills(str(mpath), out_dir, "/work")
            self.assertEqual(installed.resolve(), (out_dir / ".e2etool-skills").resolve())
            staging = json.loads((out_dir / "skill-staging.json").read_text())
            self.assertEqual(len(staging["entries"]), 1)
            self.assertFalse((out_dir / ".e2etool-skills" / "skill_a" / "scripts" / "__pycache__").exists())

    def test_gateway_errors_match_503_and_no_schedulable_account(self):
        sample = (
            "AGY_ERROR: {\"short_error\":\"request failed (code 503): No available Gemini accounts: "
            "no available accounts (no_schedulable_account)\"}"
        )
        matched = any(re.search(pat, sample) for pat in config.GATEWAY_ERRORS)
        self.assertTrue(matched, "GATEWAY_ERRORS must match 503 / no_schedulable_account")

    def test_round2_seeds_pick_best_pass_not_pass1(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            r1_p1 = td / "r1_p1.json"
            r1_p2 = td / "r1_p2.json"
            r1_p1.write_text(json.dumps({"best": {"submission_id": "p1sha", "all_geomean": 1.00}, "kernel_exports": []}))
            r1_p2.write_text(json.dumps({"best": {"submission_id": "p2sha", "all_geomean": 1.15}, "kernel_exports": []}))
            rows = {
                "tp8ep2.r1.block.moe": {"state": "passed", "result_path": str(r1_p1)},
                "tp8ep2.r1.block.moe.p2": {"state": "passed", "result_path": str(r1_p2)},
            }
            e = engine.Controller.__new__(engine.Controller)
            job = {"id": "tp8ep2.r2.block.moe", "round": 2, "stage": "block", "soft": []}
            seeds = e.seeds(job, rows)
            self.assertEqual(len(seeds), 1)
            self.assertEqual(seeds[0]["source"], "tp8ep2.r1.block.moe.p2")
            self.assertEqual(seeds[0]["submission_id"], "p2sha")

    def test_round2_materialize_uses_prior_workspace_and_injects_prior_decision(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            r0_repo = td / "r0_repo"
            r1_repo = td / "r1_repo"
            r0_sha = init_git_repo(r0_repo, {"m.py": "v = 0\n"}, "r0")
            init_git_repo(r1_repo, {"m.py": "v = 1\n", "tools/e2e/a.txt": "dropme\n"}, "r1 integrated")
            attempt = td / "attempt-1"
            attempt.mkdir()
            tmd = td / "TASK.md"
            tmd.write_text("# TASK\n")
            amd = td / "AGENTS.md"
            amd.write_text("# AGENTS\n")
            req = {
                "job_id": "tp8ep2.r2.block.moe",
                "stage": "block",
                "round": 2,
                "pass_no": 1,
                "workspace": str(r1_repo),
                "optimizer_workspace": str(td),
                "output_path": str(attempt / "result.json"),
                "request_path": str(attempt / "request.json"),
                "skills_manifest": "",
                "gpu_ids": [0],
                "task_contracts": [{"task_id": "block:moe", "task_md": {"path": str(tmd)}, "agents_md": {"path": str(amd)}}],
                "prior_round_decision": {
                    "decision": "continue",
                    "reason": "R1 left MoE untouched",
                    "estimated_headroom_pct": 3.5,
                    "next_focus": ["Optimize moe_mxfp4.cuh"],
                    "avoid": ["Do not re-tune saturated KDA"],
                },
                "config": {
                    "gates": {"correctness_mode": "semantic"},
                    "cell": {
                        "driver": {
                            "seed": {"source": str(r0_repo), "ref": r0_sha, "drop": ["tools/e2e"]},
                            "hours": {"block": 1.0},
                            "setup_seconds": 60,
                            "files": {},
                        },
                        "preflight": {"task_sections": [], "forbidden_patterns": [], "required_skills": []},
                    },
                },
            }
            camp = cell_campaign.Campaign(req, stop=None)
            camp.materialize()
            self.assertEqual((camp.root / "m.py").read_text(), "v = 1\n")
            self.assertFalse((camp.root / "tools" / "e2e").exists())
            # Also verify prior_round_decision renders cleanly via append_agents_block logic
            camp.agent_dir.mkdir(parents=True, exist_ok=True)
            (camp.agent_dir / "AGENTS.md").write_text("# AGENTS\n")
            from e2e_harness.cell_driver import append_agents_block
            append_agents_block(camp.agent_dir, "Round 2 Guidance (from Round 1 Decision)", "Optimize moe_mxfp4.cuh")
            self.assertIn("Optimize moe_mxfp4.cuh", (camp.agent_dir / "AGENTS.md").read_text())


if __name__ == "__main__":
    unittest.main()
