"""Phase 2 tests: Hiker-ledger-driven adaptive budget, non-zero fast-crash circuit breaker,
top-K passing block exports, and layer mounting all block results via ADDITIONAL.md without
mandatory inherited_seeds.json paperwork."""
from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness.cell_campaign import Campaign, Watch, decide
from e2e_harness.evidence import validate_layer_seed_inheritance
from e2e_harness.hiker import cell as hiker_cell
from e2e_harness.hiker.ledger import collect_hiker_ledger, hiker_progress, problem_sha


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _init_submit_repo(submit_dir: Path) -> list[str]:
    """Create a minimal git submit repo with 3 commits (seed + 2 candidate commits)."""
    submit_dir.mkdir(parents=True, exist_ok=True)
    _git(submit_dir, "init", "-q")
    commits = []
    for idx, body in enumerate(
        (
            "def run(x):\n    return x\n",
            "def run(x):\n    return x * 1.1  # v1\n",
            "def run(x):\n    return x * 1.3  # v2\n",
        )
    ):
        (submit_dir / "kernel.py").write_text(body)
        _git(submit_dir, "add", "-A")
        subprocess.run(
            [
                "git", "-C", str(submit_dir),
                "-c", "user.name=tester", "-c", "user.email=tester@local",
                "commit", "-qm", f"commit-{idx}",
            ],
            check=True,
        )
        commits.append(_git(submit_dir, "rev-parse", "HEAD"))
    return commits


def _iso_utc(epoch: float) -> str:
    return datetime.datetime.fromtimestamp(epoch, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class HikerAdaptiveBudgetTests(unittest.TestCase):
    def test_hiker_progress_drives_momentum_extension_and_plateau_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            attempt = td / "attempt-1"
            attempt.mkdir()
            req = {
                "run_id": "r1",
                "job_id": "tp4.r1.block.moe",
                "attempt_id": 1,
                "config_id": "c1",
                "stage": "block",
                "request_path": str(attempt / "request.json"),
                "output_path": str(attempt / "result.json"),
                "optimizer_workspace": str(td),
                "optimizer_python": sys.executable,
                "task_contracts": [{"task_id": "Custom/moe", "benchmarks_sha": "a" * 64, "workload_ids": ["w1"]}],
                "seeds": [],
                "skills": {"entries": []},
                "config": {
                    "workflow": "staged",
                    "gates": {},
                    "optimizer": {"kind": "hiker", "repo": str(td)},
                    "gpu_pool": {"lock_dirs": []},
                    "cell": {
                        "preflight": {"task_sections": [], "forbidden_patterns": []},
                        "driver": {
                            "agent_dir": "hiker-run/e2e",
                            "finish_on": "adaptive",
                            "hours": {"block": 2.0, "layer": 2.0},
                            "min_hours": 1.0,
                            "max_hours": {"block": 8.0, "layer": 8.0},
                            "extend_step_hours": 2.0,
                            "momentum_minutes": 30.0,
                            "plateau_minutes": 60.0,
                            "launch": [sys.executable, "-c", "pass"],
                            "result": {"kind": "hiker_ledger", "run_dir": "hiker-run"},
                        },
                    },
                },
            }
            camp = Campaign(req, threading.Event(), tick_s=0.1)
            camp.root.mkdir(parents=True)
            now = 1_800_000_000.0
            started = now - 7000.0  # ~1.94h elapsed, near 2h deadline
            deadline = started + 7200.0
            (camp.root / ".started_at").write_text(str(int(started)))
            (camp.root / ".deadline").write_text(str(int(deadline)))

            tdir = camp.root / "hiker-run" / "tasks" / "Custom__moe"
            (tdir / "ledger").mkdir(parents=True)
            ledger = tdir / "ledger" / "submissions.csv"

            # 1. Recent improving official submission (10 min ago) -> triggers commit_momentum extend!
            t1 = now - 3600.0
            t2 = now - 600.0
            ledger.write_text(
                "seq,ticket,agent,commit,ts_eval_end,n_passed,n_total,score_mean,eval_status,speedup_vs_baseline_geomean\n"
                f"0,t-0,w,aaa111,{_iso_utc(t1)},1,1,1.10,ok,1.10\n"
                f"1,t-1,w,bbb222,{_iso_utc(t2)},1,1,1.25,ok,1.25\n"
            )
            prog = hiker_progress(camp.root / "hiker-run", "Custom/moe")
            self.assertEqual(prog["n_passing"], 2)
            self.assertAlmostEqual(prog["best_score"], 1.25)
            self.assertAlmostEqual(prog["last_improvement_ts"], int(t2), delta=1.5)

            action, detail = camp.adaptive_check(now, deadline)
            self.assertEqual(action, "extend")
            self.assertEqual(detail["trigger"], "commit_momentum")
            self.assertAlmostEqual(detail["hiker_best_score"], 1.25)
            self.assertEqual(detail["hiker_n_passing"], 2)

            # 2. Stale improvement (90 min ago) + worse recent submission (5 min ago) -> plateau!
            t_old = now - 5400.0
            t_worse = now - 300.0
            ledger.write_text(
                "seq,ticket,agent,commit,ts_eval_end,n_passed,n_total,score_mean,eval_status,speedup_vs_baseline_geomean\n"
                f"0,t-0,w,aaa111,{_iso_utc(t_old)},1,1,1.25,ok,1.25\n"
                f"1,t-1,w,bbb222,{_iso_utc(t_worse)},1,1,1.20,ok,1.20\n"
            )
            action2, detail2 = camp.adaptive_check(now, deadline + 3600.0)
            self.assertEqual(action2, "plateau")
            self.assertEqual(detail2["trigger"], "plateau")
            self.assertAlmostEqual(detail2["hiker_best_score"], 1.25)


class FastCrashCircuitBreakerTests(unittest.TestCase):
    def test_decide_returns_crash_stop_when_threshold_reached(self):
        drv = {"fast_rounds": 5, "max_fast_crashes": 3}
        w_ok = Watch(now=100, deadline=1000, launcher_alive=False, done=False, rounds_gained=0, fast_crashes=2)
        self.assertEqual(decide(w_ok, drv, False), "start")
        w_trip = Watch(now=100, deadline=1000, launcher_alive=False, done=False, rounds_gained=0, fast_crashes=3)
        self.assertEqual(decide(w_trip, drv, False), "crash_stop")

    def test_campaign_trips_circuit_breaker_and_surfaces_run_log_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            attempt = td / "attempt-1"
            attempt.mkdir()
            task_md = td / "TASK.md"
            task_md.write_text("# T\n\n## Objective\nTest.\n")
            dev_md = td / "DEVICE.md"
            dev_md.write_text("# D\n\n## Environment\nE\n\n## GPU\nG\n\n## Profiling\nP\n")
            crasher = td / "crash.py"
            crasher.write_text(
                "import sys\n"
                "print('FileNotFoundError: /missing/captured_seed.pt', flush=True)\n"
                "sys.exit(1)\n"
            )

            req = {
                "run_id": "r1",
                "job_id": "tp4.r1.block.moe",
                "attempt_id": 1,
                "config_id": "c1",
                "stage": "block",
                "request_path": str(attempt / "request.json"),
                "output_path": str(attempt / "result.json"),
                "optimizer_workspace": str(td),
                "optimizer_python": sys.executable,
                "task_contracts": [
                    {
                        "task_id": "E2E/moe",
                        "benchmarks_sha": "a" * 64,
                        "workload_ids": ["w1"],
                        "task_md": {"path": str(task_md), "sha256": hashlib.sha256(task_md.read_bytes()).hexdigest()},
                    }
                ],
                "seeds": [],
                "skills": {"entries": []},
                "config": {
                    "workflow": "staged",
                    "gates": {},
                    "optimizer": {"kind": "generic", "repo": str(td)},
                    "gpu_pool": {"lock_dirs": []},
                    "cell": {
                        "device_doc": str(dev_md),
                        "preflight": {
                            "task_sections": ["Objective"],
                            "required_device_sections": ["Environment", "GPU", "Profiling"],
                            "forbidden_patterns": [],
                            "required_skills": [],
                        },
                        "driver": {
                            "hours": {"block": 2.0, "layer": 2.0},
                            "fast_crash_s": 60,
                            "max_fast_crashes": 3,
                            "launch": [sys.executable, str(crasher)],
                            "result": {"kind": "command", "argv": [sys.executable, "-c", "pass"]},
                        },
                    },
                },
            }

            t0 = time.time()
            result = Campaign(req, threading.Event(), tick_s=0.05).run()
            elapsed = time.time() - t0
            self.assertLess(elapsed, 15.0)
            self.assertEqual(result["status"], "failed")
            self.assertIn("circuit breaker tripped", result["reason"])
            self.assertIn("FileNotFoundError: /missing/captured_seed.pt", result["reason"])


class LayerAllBlockResultsAndNoPaperworkTests(unittest.TestCase):
    def test_collect_hiker_ledger_exports_top_k_candidates_and_layer_mounts_all_in_additional_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 1. Build a realistic Hiker task dir with 2 distinct passing commits.
            block_attempt = td / "block-attempt"
            block_attempt.mkdir()
            run_dir = block_attempt / "cell" / "hiker-run"
            tdir = run_dir / "tasks" / "E2E__moe"
            prob = tdir / "task" / "problem"
            prob.mkdir(parents=True)
            (prob / "definition.json").write_text(json.dumps({"name": "moe"}))
            (prob / "reference.py").write_text("def run(x): return x\n")
            (prob / "workload.jsonl").write_text('{"uuid": "w1", "axes": {"bs": 1}}\n')
            (prob / "eval.py").write_text("# eval\n")
            eval_sha = hashlib.sha256((prob / "eval.py").read_bytes()).hexdigest()
            bsha = problem_sha(prob)

            commits = _init_submit_repo(tdir / "submit")
            e1 = tdir / "evals" / "c1"
            e2 = tdir / "evals" / "c2"
            e1.mkdir(parents=True)
            e2.mkdir(parents=True)
            (e1 / "detail.csv").write_text("workload_index,status,latency_ms,baseline_latency_ms\n1,PASSED,0.80,1.00\n")
            (e2 / "detail.csv").write_text("workload_index,status,latency_ms,baseline_latency_ms\n1,PASSED,0.70,1.00\n")
            (tdir / "ledger").mkdir(parents=True)
            (tdir / "ledger" / "submissions.csv").write_text(
                "seq,ticket,agent,commit,msg,n_passed,n_total,score_mean,eval_status,detail_csv,speedup_vs_baseline_geomean\n"
                f"0,t-0,w,{commits[1]},v1 fused quant,1,1,1.25,ok,{e1 / 'detail.csv'},1.25\n"
                f"1,t-1,w,{commits[2]},v2 persistent mma,1,1,1.43,ok,{e2 / 'detail.csv'},1.43\n"
            )

            class _FakeCampaign:
                root = block_attempt / "cell"
                attempt = block_attempt
                driver = {"result": {"kind": "hiker_ledger", "run_dir": "hiker-run"}}
                contract = {
                    "task_id": "E2E/moe",
                    "benchmarks_sha": bsha,
                    "workload_ids": ["w1"],
                    "precision_contract": {"evaluator_sha256": eval_sha},
                }

            collected = collect_hiker_ledger(_FakeCampaign())
            self.assertIsNotNone(collected)
            self.assertEqual(len(collected["candidate_exports"]), 2)
            self.assertEqual(collected["candidate_exports"][0]["rank"], 1)
            self.assertAlmostEqual(collected["candidate_exports"][0]["all_geomean"], 1.43)
            self.assertEqual(collected["candidate_exports"][1]["rank"], 2)
            self.assertAlmostEqual(collected["candidate_exports"][1]["all_geomean"], 1.25)

            # 2. Stage those block results into a layer cell (default require_layer_seed_inheritance=False).
            layer_attempt = td / "layer-attempt"
            layer_attempt.mkdir()
            task_md = td / "layer-TASK.md"
            task_md.write_text("# Layer\n\n## Objective\nLayer.\n")
            dev_md = td / "DEVICE.md"
            dev_md.write_text("# D\n\n## Environment\nE\n\n## GPU\nG\n\n## Profiling\nP\n")

            layer_req = {
                "run_id": "r1",
                "job_id": "tp4.r1.layer",
                "attempt_id": 1,
                "config_id": "c1",
                "stage": "layer",
                "request_path": str(layer_attempt / "request.json"),
                "output_path": str(layer_attempt / "result.json"),
                "optimizer_workspace": str(td),
                "optimizer_python": sys.executable,
                "task_contracts": [
                    {
                        "task_id": "E2E/layer",
                        "benchmarks_sha": "b" * 64,
                        "workload_ids": ["w1"],
                        "task_md": {"path": str(task_md), "sha256": hashlib.sha256(task_md.read_bytes()).hexdigest()},
                    }
                ],
                "seeds": [
                    {
                        "name": "block-moe",
                        "source": "tp4.r1.block.moe",
                        "submission_id": collected["best"]["submission_id"],
                        "all_geomean": collected["best"]["all_geomean"],
                        "kernel_exports": collected["kernel_exports"],
                        "candidate_exports": collected["candidate_exports"],
                    }
                ],
                "skills": {"entries": []},
                "config": {
                    "workflow": "staged",
                    "gates": {},  # default: require_layer_seed_inheritance=False
                    "optimizer": {"kind": "hiker", "repo": str(td)},
                    "gpu_pool": {"lock_dirs": []},
                    "cell": {
                        "device_doc": str(dev_md),
                        "preflight": {
                            "task_sections": ["Objective"],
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

            # Validation passes WITHOUT inherited_seeds.json by default!
            validate_layer_seed_inheritance({}, layer_req)

            camp = Campaign(layer_req, threading.Event(), tick_s=0.1)
            camp.prepare()

            # ADDITIONAL.md contains fixed Upstream Block Results guidance with both ranked candidates
            # and does NOT demand inherited_seeds.json paperwork.
            add_text = (camp.agent_dir / "ADDITIONAL.md").read_text()
            self.assertIn("Upstream Block Results & Forward-Compute-Only Scope", add_text)
            self.assertIn("block-moe", add_text)
            self.assertIn("v2 persistent mma", add_text)
            self.assertIn("v1 fused quant", add_text)
            self.assertNotIn("inherited_seeds.json", add_text)

            # Both best and ranked candidate files are staged on disk.
            seeds_manifest = Path(camp.values(100)["seeds_manifest"])
            sm = json.loads(seeds_manifest.read_text())
            self.assertFalse(sm["require_layer_seed_inheritance"])
            self.assertEqual(len(sm["entries"][0]["candidates"]), 2)
            for sc in sm["entries"][0]["candidates"]:
                cand_dir = seeds_manifest.parent / sc["rel_dir"]
                self.assertTrue((cand_dir / "kernel.py").is_file(), cand_dir)

            # Hiker cell stages all candidates into .agent-home and embeds them in flow/prompts/round.md.
            hiker_home = td / "hiker-home"
            hiker_cell.stage_seeds(str(seeds_manifest), hiker_home)
            self.assertFalse((hiker_home / "claude" / "e2etool-seeds" / "inherited_seeds.template.json").exists())
            skill_txt = (hiker_home / "claude" / "skills" / "e2etool-layer-seeds" / "SKILL.md").read_text()
            self.assertIn("Select & Compose Best Upstream Block Kernels", skill_txt)
            self.assertNotIn("inherited_seeds.json", skill_txt)

            flow_meta = hiker_cell.write_cell_flow(
                camp.root / "hiker-run",
                "E2E/layer",
                e2e_dir=camp.agent_dir,
                seeds_manifest=seeds_manifest,
            )
            self.assertEqual(flow_meta["layer_block_seeds"], ["block-moe"])
            self.assertFalse(flow_meta["require_layer_seed_inheritance"])
            round_md = (camp.root / "hiker-run" / "flow" / "prompts" / "round.md").read_text()
            self.assertIn("Upstream Block Results (Layer Starting Point)", round_md)
            self.assertIn("2 passing candidate(s)", round_md)
            self.assertNotIn("inherited_seeds.json", round_md)


if __name__ == "__main__":
    unittest.main()
