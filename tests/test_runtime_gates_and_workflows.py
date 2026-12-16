"""Comprehensive unit & integration tests for Harness v8 upgrades (PR 1 through PR 4):
- PR 1: matrix-less serving_opt validation/preflight + baseline_smoke contract gate
- PR 2: soft WRAP_UP signal, live budget_override hot-reload, cross-attempt inheritance,
        and generic Python stage_runner with .last_good.json rollback
- PR 3: per-case / MAD / adaptive CV gates, batch round_probe_argv, steady_pressure mode,
        and preemption / throughput stability gates
- PR 4: parallel tracks + compose stage + import-branch CLI, stratified layer_archetypes
        capture coverage, and sweep-line solo-time physical-wall gating
"""

from __future__ import annotations

import http.server
import json
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness import (  # noqa: E402
    accept,
    cli,
    config,
    evidence,
    mock,
    preflight,
    resources,
    stage_runner,
)
from e2e_harness.engine import Controller  # noqa: E402


def _init_git_repo(path: Path, filename: str = "app.py", content: str = "x = 1\n") -> str:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=path, check=True)
    (path / filename).write_text(content)
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=path, check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()


class PR1ContractAndPreflightTests(unittest.TestCase):
    def test_serving_opt_validates_and_preflights_without_matrix_in_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ws = td / "model"
            opt = td / "optimizer"
            ws_head = _init_git_repo(ws)
            _init_git_repo(opt, "opt.py", "y = 1\n")
            art = td / "trace.json"
            art.write_text('{"ok": true}\n')
            out_path = td / "result.json"
            req_path = td / "request.json"
            # Intentionally omit `matrix` (reproducing the production serving_opt KeyError).
            req = {
                "run_id": "r1",
                "job_id": "tp4.r1.serving_opt",
                "attempt_id": "a1",
                "config_id": "c1",
                "stage": "serving_opt",
                "simulate": False,
                "workspace": str(ws),
                "optimizer_workspace": str(opt),
                "request_path": str(req_path),
                "output_path": str(out_path),
                "config": {"optimizer": {"kind": "generic"}, "gates": dict(config.DEFAULT_GATES)},
            }
            res = {
                "run_id": "r1",
                "job_id": "tp4.r1.serving_opt",
                "attempt_id": "a1",
                "config_id": "c1",
                "status": "ok",
                "simulated": False,
                "correctness_passed": True,
                "candidate_commit": ws_head,
                "launch_argv": ["echo", "start"],
                "rollback_argv": ["echo", "stop"],
                "changes": [
                    {
                        "name": "metadata_fusion",
                        "guard": "batch <= 32",
                        "mechanism": "fuse metadata preparation",
                    }
                ],
                "serving_ab": {
                    "order": "ABBA",
                    "baseline_median_ms": 50.0,
                    "candidate_median_ms": 42.0,
                    "speedup": 50.0 / 42.0,
                    "sanity_passed": True,
                },
                "artifacts": [{"path": str(art), "sha256": evidence.file_hash(art)}],
            }
            config.write_json(req_path, req)
            config.write_json(out_path, res)
            evidence.validate_result(res, req, td)
            self.assertEqual(preflight.check_stage(req_path), [])

    def test_baseline_smoke_gate_enforced_when_required(self):
        cfg = mock.demo_config()
        cfg["simulate_retry"] = False
        cfg["budget"]["rounds"] = 1
        cfg["gates"] = {"require_baseline_smoke": True}
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg_path = td / "campaign.json"
            config.write_json(cfg_path, cfg)
            loaded = config.load_config(cfg_path)
            report = Controller(loaded, td / "run", simulate=True, backend=mock.MockBackend()).run()
            self.assertEqual(report["status"], "complete")

            # Verify failing baseline_smoke is rejected explicitly.
            with self.assertRaisesRegex(ValueError, "failed on unmodified baseline"):
                evidence.validate_baseline_smoke(
                    {
                        "passed": True,
                        "checks": [{"name": "parity", "passed": False, "detail": "missing field"}],
                    }
                )
            with self.assertRaisesRegex(ValueError, "baseline_smoke must be an object"):
                evidence.validate_baseline_smoke(None)


class PR2SoftTimeoutLiveExtendAndStageRunnerTests(unittest.TestCase):
    def test_run_process_emits_wrap_up_signal_before_hard_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            wrap_path = td / "WRAP_UP"
            log_path = td / "proc.log"
            stop = threading.Event()
            script = (
                "import pathlib, sys, time\n"
                "p = pathlib.Path(sys.argv[1])\n"
                "deadline = time.time() + 5\n"
                "while time.time() < deadline:\n"
                "    if p.exists():\n"
                "        print('SAW_WRAP_UP', p.read_text().strip())\n"
                "        sys.exit(0)\n"
                "    time.sleep(0.05)\n"
                "sys.exit(1)\n"
            )
            resources.run_process(
                [sys.executable, "-c", script, str(wrap_path)],
                cwd=str(td),
                log=str(log_path),
                timeout=3.0,
                stop=stop,
                wrap_up_path=str(wrap_path),
                wrap_up_before=2.2,
            )
            self.assertTrue(wrap_path.is_file())
            self.assertIn("SAW_WRAP_UP", log_path.read_text())

    def test_live_budget_override_hot_reloads_wall_and_stage_seconds(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg = mock.demo_config()
            cfg["budget"]["wall_seconds"] = 3600
            cfg["budget"]["stage_seconds"] = 60
            cfg_path = td / "campaign.json"
            config.write_json(cfg_path, cfg)
            loaded = config.load_config(cfg_path)
            run_dir = td / "run"
            ctrl = Controller(loaded, run_dir, simulate=True, backend=mock.MockBackend())
            ctrl.initialize()
            old_deadline = ctrl.deadline
            try:
                rc = cli.main(
                    ["extend", str(run_dir), "--wall-seconds", "86400", "--stage-seconds", "7200", "--live"]
                )
                self.assertEqual(rc, 0)
                self.assertTrue(ctrl._reload_budget_override())
                self.assertEqual(ctrl.cfg["budget"]["wall_seconds"], 86400)
                self.assertEqual(ctrl.cfg["budget"]["stage_seconds"], 7200)
                self.assertGreater(ctrl.deadline, old_deadline + 80000)
            finally:
                ctrl.db.close()

    def test_stage_runner_records_and_restores_last_good_on_dirty_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ws = td / "model"
            opt = td / "optimizer"
            good_head = _init_git_repo(ws, "kernel.py", "VERSION = 1\n")
            opt_head = _init_git_repo(opt, "eval.py", "OK = True\n")
            art = td / "trace.json"
            art.write_text('{"ok": true}\n')
            req_path = td / "request.json"
            out_path = td / "result.json"
            req = {
                "run_id": "r1",
                "job_id": "tp4.r1.serving_opt",
                "attempt_id": "a1",
                "config_id": "c1",
                "stage": "serving_opt",
                "simulate": False,
                "workspace": str(ws),
                "optimizer_workspace": str(opt),
                "request_path": str(req_path),
                "output_path": str(out_path),
                "parallel": {"name": "tp4", "rank_mapping": "4-rank TP"},
                "config": {"optimizer": {"kind": "generic"}, "gates": dict(config.DEFAULT_GATES)},
            }
            good_res = {
                "run_id": "r1",
                "job_id": "tp4.r1.serving_opt",
                "attempt_id": "a1",
                "config_id": "c1",
                "status": "ok",
                "simulated": False,
                "correctness_passed": True,
                "candidate_commit": good_head,
                "launch_argv": ["echo", "start"],
                "rollback_argv": ["echo", "stop"],
                "changes": [{"name": "c1", "guard": "b<=16", "mechanism": "fuse"}],
                "serving_ab": {
                    "order": "ABBA",
                    "baseline_median_ms": 20.0,
                    "candidate_median_ms": 16.0,
                    "speedup": 1.25,
                    "sanity_passed": True,
                },
                "artifacts": [{"path": str(art), "sha256": evidence.file_hash(art)}],
            }
            config.write_json(req_path, req)
            config.write_json(out_path, good_res)
            meta = stage_runner.record_last_good(req_path, frozen_opt_head=opt_head)
            self.assertEqual(meta["workspace_head"], good_head)

            # Simulate a mid-turn crash leaving dirty files and broken result.json.
            bad_script = (
                "import pathlib, sys\n"
                "ws = pathlib.Path(sys.argv[1])\n"
                "out = pathlib.Path(sys.argv[2])\n"
                "(ws / 'kernel.py').write_text('BROKEN = 999\\n')\n"
                "(ws / 'stray.tmp').write_text('junk')\n"
                "out.write_text('{bad json')\n"
                "sys.exit(1)\n"
            )
            rc, errs = stage_runner.run_stage_command(
                req_path,
                [sys.executable, "-c", bad_script, str(ws), str(out_path)],
                frozen_opt_head=opt_head,
            )
            self.assertEqual(rc, 0, f"expected recovery from .last_good.json, got {errs}")
            self.assertEqual((ws / "kernel.py").read_text(), "VERSION = 1\n")
            self.assertFalse((ws / "stray.tmp").exists())
            self.assertEqual(config.read_json(out_path)["candidate_commit"], good_head)

    def test_cross_attempt_inheritance_copies_attempts_ledger_and_last_good_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg = mock.demo_config()
            cfg_path = td / "campaign.json"
            config.write_json(cfg_path, cfg)
            loaded = config.load_config(cfg_path)
            run_dir = td / "run"
            ctrl = Controller(loaded, run_dir, simulate=False, backend=mock.MockBackend())
            prev_attempt = run_dir / "jobs" / "tp4.r1.layer" / "attempt-1"
            prev_ws = prev_attempt / "model"
            _init_git_repo(prev_ws, "m.py", "V = 1\n")
            (prev_ws / "m.py").write_text("V = 2\n")
            subprocess.run(["git", "add", "."], cwd=prev_ws, check=True)
            subprocess.run(["git", "commit", "-qm", "v2 win"], cwd=prev_ws, check=True)
            win_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=prev_ws, text=True).strip()
            (prev_attempt / "cell").mkdir(parents=True, exist_ok=True)
            (prev_attempt / "cell" / "ATTEMPTS.md").write_text("# Attempts\n- v2 win\n")
            config.write_json(
                prev_attempt / "cell" / ".last_good.json",
                {"workspace": str(prev_ws), "workspace_head": win_head},
            )
            next_attempt = run_dir / "jobs" / "tp4.r1.layer" / "attempt-2"
            next_ws = next_attempt / "model"
            _init_git_repo(next_ws, "m.py", "V = 0\n")
            info = ctrl._inherit_prior_attempt(
                {"id": "tp4.r1.layer"}, 2, next_attempt, next_ws, "TimeoutError"
            )
            self.assertIsNotNone(info)
            self.assertEqual(info["inherited_commit"], win_head)
            self.assertEqual((next_ws / "m.py").read_text(), "V = 2\n")
            self.assertIn("ATTEMPTS.md", info["files"])


class _SteadyServerHandler(http.server.BaseHTTPRequestHandler):
    req_count = 0

    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/metrics":
            body = (
                "engine_spec_verify_calls_total 20\n"
                "engine_num_preemptions_total 0\n"
                "engine_kv_cache_usage_perc 0.72\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        frames = [
            {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": " there"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 4}},
        ]
        for fr in frames:
            time.sleep(0.01)
            self.wfile.write(f"data: {json.dumps(fr)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class _TCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True


class PR3RobustGatesAndSteadyPressureTests(unittest.TestCase):
    def _sample(self, tps, preemptions=None, decay=None):
        return {
            "output_tokens": int(round(tps * 10)),
            "elapsed_s": 10.0,
            "throughput": float(tps),
            "ttft_p99_ms": 20.0,
            "tpot_p99_ms": 4.0,
            "peak_memory_gb": 10.0,
            "error_rate": 0.0,
            "fallback_rate": 0.0,
            "route_hits": 100,
            "preemptions": preemptions,
            "throughput_decay_ratio": decay,
        }

    def test_adaptive_cv_and_mad_prevent_baseline_noise_false_rejection(self):
        # Reproduce R1 bs4-mixed where unmodified baseline itself had CV=0.0582 > 0.05.
        base_tps = [244.5, 265.5, 236.0, 219.4, 245.1, 252.5]
        cand_tps = [278.0, 290.0, 272.0, 265.0, 285.0, 282.0]
        res = {
            "measurements": [
                {
                    "case_id": "bs4-mixed",
                    "quality_passed": True,
                    "baseline_samples": [self._sample(x) for x in base_tps],
                    "candidate_samples": [self._sample(x) for x in cand_tps],
                }
            ]
        }
        # Static pstdev rejects even though candidate is faster and tighter than baseline.
        strict = evidence.compare(res, {**config.DEFAULT_GATES})
        self.assertFalse(strict["accepted"])
        self.assertTrue(any("CV=" in r for r in strict["reasons"]))

        # Adaptive CV factor (1.5x baseline CV) accepts cleanly and records case_stability.
        adaptive = evidence.compare(res, {**config.DEFAULT_GATES, "adaptive_cv_factor": 1.5})
        self.assertTrue(adaptive["accepted"], adaptive["reasons"])
        self.assertIn("bs4-mixed", adaptive["case_stability"])

        # Per-case max_cv map also works.
        per_case = evidence.compare(
            res, {**config.DEFAULT_GATES, "max_cv": {"default": 0.05, "bs4-mixed": 0.08}}
        )
        self.assertTrue(per_case["accepted"], per_case["reasons"])

        # Robust MAD estimator resists a single outlier wave.
        res_outlier = {
            "measurements": [
                {
                    "case_id": "bs4-mixed",
                    "quality_passed": True,
                    "baseline_samples": [self._sample(x) for x in [250, 252, 249, 251, 250, 170]],
                    "candidate_samples": [self._sample(x) for x in [300, 302, 299, 301, 300, 210]],
                }
            ]
        }
        mad_dec = evidence.compare(res_outlier, {**config.DEFAULT_GATES, "cv_method": "mad"})
        self.assertTrue(mad_dec["accepted"], mad_dec["reasons"])

    def test_preemption_and_throughput_stability_gates(self):
        res = {
            "measurements": [
                {
                    "case_id": "steady-128",
                    "quality_passed": True,
                    "baseline_samples": [self._sample(4500, preemptions=18, decay=0.61)] * 3,
                    "candidate_samples": [self._sample(8800, preemptions=0, decay=0.98)] * 3,
                }
            ]
        }
        ok = evidence.compare(
            res,
            {**config.DEFAULT_GATES, "max_preemptions": 0, "min_throughput_stability": 0.85},
        )
        self.assertTrue(ok["accepted"], ok["reasons"])

        bad_res = {
            "measurements": [
                {
                    "case_id": "steady-128",
                    "quality_passed": True,
                    "baseline_samples": [self._sample(4500, preemptions=18, decay=0.61)] * 3,
                    "candidate_samples": [self._sample(5000, preemptions=5, decay=0.70)] * 3,
                }
            ]
        }
        bad = evidence.compare(
            bad_res,
            {**config.DEFAULT_GATES, "max_preemptions": 0, "min_throughput_stability": 0.85},
        )
        self.assertFalse(bad["accepted"])
        self.assertTrue(any("preemptions" in r for r in bad["reasons"]))
        self.assertTrue(any("throughput_decay_ratio" in r for r in bad["reasons"]))

    def test_steady_pressure_run_and_round_probe_argv(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            probe_script = td / "probe.py"
            probe_script.write_text(
                "import json; print(json.dumps({'round_ms': 56.4, 'accept_len': 2.67, 'verify_calls': 40}))\n"
            )
            with _TCPServer(("127.0.0.1", 0), _SteadyServerHandler) as srv:
                port = srv.server_address[1]
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                try:
                    site = accept.Site(
                        path=td / "site.json",
                        sha256="0" * 64,
                        name="fixture",
                        server=accept.Server(
                            ("echo", "{repo}"),
                            (),
                            port,
                            "/health",
                            10.0,
                            (),
                            (),
                            (sys.executable, str(probe_script)),
                            (),
                        ),
                        api=accept.Api(f"http://127.0.0.1:{port}", "fixture-model"),
                        perf=accept.Perf(16, {}, 0, 1, td / "p", td / "pl"),
                        matrix=(),
                        memory_argv=(),
                        quality=accept.QualityFiles(td / "c", td / "l", td / "j"),
                        gates=dict(config.DEFAULT_GATES),
                        suites={},
                        deployment={},
                    )
                    entry = accept.MatrixEntry("steady-c2", 2, "short", (), mode="steady_pressure", duration_s=0.35, concurrency=2)
                    prompts = [{"id": f"p{i}", "messages": [{"role": "user", "content": "hi"}]} for i in range(4)]
                    sample = accept.steady_pressure_run(site, entry, prompts, {"chat_template_kwargs": {}})
                    self.assertEqual(sample["mode"], "steady_pressure")
                    self.assertGreater(sample["completed_requests"], 0)
                    self.assertAlmostEqual(sample["round_ms"], 56.4)
                    self.assertAlmostEqual(sample["accept_len"], 2.67)
                    self.assertAlmostEqual(sample["kv_usage_peak"], 0.72)
                    self.assertEqual(sample["preemptions"], 0.0)
                    self.assertIsNotNone(sample["throughput_decay_ratio"])
                finally:
                    srv.shutdown()


class PR4ComposeStratifiedCaptureAndSweepLineTests(unittest.TestCase):
    def test_parallel_tracks_compose_stage_and_import_branch(self):
        cfg = mock.demo_config()
        cfg["parallel"] = [
            {
                "name": "tp4",
                "world_size": 4,
                "tp": 4,
                "dp": 1,
                "rank_mapping": "4-rank TP",
                "speculation": "draft_a",
                "layer_archetypes": [
                    {"id": "index_source", "count": 8},
                    {"id": "consumer", "count": 30},
                    {"id": "local_only", "count": 2},
                ],
                "routes": [],
            }
        ]
        cfg["simulate_retry"] = False
        cfg["budget"].update(rounds=1, serving_opt_enabled=True, parallel_tracks=True)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg_path = td / "campaign.json"
            config.write_json(cfg_path, cfg)
            loaded = config.load_config(cfg_path)
            run_dir = td / "run"
            report = Controller(loaded, run_dir, simulate=True, backend=mock.MockBackend()).run()
            self.assertEqual(report["status"], "complete")
            self.assertIn("tp4.r1.integrate", report["jobs"])
            self.assertIn("tp4.r1.serving_opt", report["jobs"])
            self.assertIn("tp4.r1.compose", report["jobs"])
            self.assertEqual(report["jobs"]["tp4.r1.compose"]["state"], "passed")
            self.assertEqual(report["winners"]["tp4"]["commit_job"], "tp4.r1.compose")

            # Test import-branch CLI registers an external git branch with provenance.
            ext_repo = td / "ext-node-branch"
            ext_head = _init_git_repo(ext_repo, "sparse_indexer.py", "FAST = True\n")
            rc = cli.main(
                [
                    "import-branch",
                    str(run_dir),
                    "--name",
                    "node2-sparse-indexer",
                    "--repo",
                    str(ext_repo),
                    "--track",
                    "kernel_layer",
                    "--description",
                    "External node sparse indexer win",
                ]
            )
            self.assertEqual(rc, 0)
            reg = config.read_json(run_dir / "imported_branches.json")
            self.assertEqual(len(reg), 1)
            self.assertEqual(reg[0]["commit"], ext_head)
            self.assertTrue(Path(reg[0]["snapshot_path"]).is_dir())

    def test_stratified_capture_rejects_missing_archetype(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            art = td / "raw.json"
            art.write_text("{}\n")
            req = {
                "run_id": "r1",
                "job_id": "tp4.r0.capture",
                "attempt_id": "a1",
                "config_id": "c1",
                "stage": "capture",
                "simulate": True,
                "matrix": [{"id": "c1"}],
                "parallel": {
                    "layer_archetypes": [
                        {"id": "index_source", "count": 8},
                        {"id": "consumer", "count": 30},
                    ]
                },
                "capabilities": {},
                "config": {"gates": dict(config.DEFAULT_GATES)},
            }
            res = {
                "run_id": "r1",
                "job_id": "tp4.r0.capture",
                "attempt_id": "a1",
                "config_id": "c1",
                "status": "ok",
                "simulated": True,
                "artifacts": [{"path": str(art), "sha256": evidence.file_hash(art)}],
                "captures": [
                    {
                        "case_id": "c1",
                        "modules": [
                            {
                                "name": "attn",
                                "phase": "decode",
                                "rank": 0,
                                "dtype": "bf16",
                                "kv_layout": "paged",
                                "actual_m": 16,
                                "padded_m": 16,
                                "kv_length_min": 1024,
                                "kv_length_max": 1024,
                                "layer_archetype": "index_source",
                            }
                        ],
                    }
                ],
                "task_contracts": {},
            }
            with self.assertRaisesRegex(ValueError, "misses declared layer_archetypes.*consumer"):
                evidence.validate_result(res, req, td)

    def test_sweep_line_physical_wall_validation_and_decide_guard(self):
        breakdown = {
            "basis": "device_trace",
            "total_step_ms": 60.0,
            "buckets": {"in_layer": 54.0, "spec_draft": 4.4, "out_of_layer_host_idle": 1.6},
            "out_of_layer_share": 0.0267,
            "host_idle_share": 0.0115,
            "sweep_line": {
                "device_duty_cycle": 0.9885,
                "device_idle_ms": 0.69,
                "non_dominant_solo_ms": 0.12,
                "kernels_per_step": 1066.5,
                "solo_top_ops": [
                    {"name": "moe_ffn", "total_ms": 25.3, "solo_ms": 18.2, "overlap_pct": 28.1},
                    {"name": "rmsnorm_small", "total_ms": 0.40, "solo_ms": 0.02, "overlap_pct": 95.0},
                ],
            },
        }
        evidence.validate_step_breakdown(breakdown)
        wall = evidence.physical_wall_reached(breakdown)
        self.assertTrue(wall["reached"])

        # Continuing past physical wall without wall_override_reason is refused.
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            art = td / "raw.json"
            art.write_text("{}\n")
            req = {
                "run_id": "r1",
                "job_id": "tp4.r1.decide",
                "attempt_id": "a1",
                "config_id": "c1",
                "stage": "decide",
                "simulate": True,
                "decision_context": {"physical_wall_status": wall},
            }
            res = {
                "run_id": "r1",
                "job_id": "tp4.r1.decide",
                "attempt_id": "a1",
                "config_id": "c1",
                "status": "ok",
                "simulated": True,
                "decision": "continue",
                "reason": "want to keep trying small fusions",
                "next_focus": ["tiny_norm"],
                "artifacts": [{"path": str(art), "sha256": evidence.file_hash(art)}],
            }
            with self.assertRaisesRegex(ValueError, "wall_override_reason is required"):
                evidence.validate_result(res, req, td)

            res["wall_override_reason"] = "Switching to algorithmic scheduling / preemption elimination"
            evidence.validate_result(res, req, td)

    def test_compose_stage_rejects_unverified_hook_or_zero_route_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            art = td / "raw.json"
            art.write_text("{}\n")
            req = {
                "run_id": "r1",
                "job_id": "tp4.r1.compose",
                "attempt_id": "a1",
                "config_id": "c1",
                "stage": "compose",
                "simulate": True,
                "config": {"gates": dict(config.DEFAULT_GATES)},
            }
            base_res = {
                "run_id": "r1",
                "job_id": "tp4.r1.compose",
                "attempt_id": "a1",
                "config_id": "c1",
                "status": "ok",
                "simulated": True,
                "correctness_passed": True,
                "candidate_commit": "abc123",
                "launch_argv": ["echo", "start"],
                "rollback_argv": ["echo", "stop"],
                "composed_sources": [{"name": "layer", "ref": "aaa"}, {"name": "host", "ref": "bbb"}],
                "hook_audit": [
                    {"hook_point": "Runner.load_model", "owners": ["layer", "host"], "chaining_verified": True}
                ],
                "coverage": {"route_hits": 0, "fallback_rate": 0.0},
                "artifacts": [{"path": str(art), "sha256": evidence.file_hash(art)}],
            }
            with self.assertRaisesRegex(ValueError, "route_hits: out of range"):
                evidence.validate_result(base_res, req, td)

            bad_hook = {
                **base_res,
                "coverage": {"route_hits": 100, "fallback_rate": 0.0},
                "hook_audit": [
                    {"hook_point": "Runner.load_model", "owners": ["layer", "host"], "chaining_verified": False}
                ],
            }
            with self.assertRaisesRegex(ValueError, "chaining_verified must be true"):
                evidence.validate_result(bad_hook, req, td)


class AutonomousWorkflowAndFlexibleContractTests(unittest.TestCase):
    def _minimal_autonomous_cfg(self, repo: Path):
        # Notice: NO optimizer, NO cell.agents_template, NO decomposition, NO selection required!
        return {
            "workflow": "autonomous",
            "model": {"repo": str(repo), "weights": "CPU_FIXTURE"},
            "batch_sizes": [1, 4],
            "batch_scope": "global_requests",
            "gpu_pool": {"ids": [0, 1, 2, 3]},
            "parallel": [
                {
                    "name": "tp4",
                    "world_size": 4,
                    "tp": 4,
                    "dp": 1,
                    "rank_mapping": "4-rank TP group",
                    "speculation": "none",
                }
            ],
            "lengths": [
                {
                    "name": "short",
                    "distribution": "uniform",
                    "input_tokens": [1024, 1024],
                    "output_tokens": 32,
                }
            ],
            "budget": {
                "wall_seconds": 3600,
                "stage_seconds": 60,
                "queue_seconds": 60,
                "attempts": 2,
                "max_rounds": 4,
                "auto_full": True,
                "workers": 2,
            },
            "simulate_fast_e2e": True,
            "simulate_round2_pass": True,
            "simulate_optimize_stop_round": 2,
            "agent": {"argv": ["cpu-fixture-agent", "{prompt}"]},
        }

    def test_autonomous_workflow_runs_minimal_baseline_optimize_e2e_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            repo = td / "model"
            repo.mkdir()
            cfg = self._minimal_autonomous_cfg(repo)
            cfg_path = td / "campaign.json"
            config.write_json(cfg_path, cfg)
            loaded = config.load_config(cfg_path)
            self.assertEqual(loaded["workflow"], "autonomous")
            self.assertEqual(loaded["gates"]["contract_mode"], "flexible")
            run_dir = td / "run"
            report = Controller(loaded, run_dir, simulate=True, backend=mock.MockBackend()).run()
            self.assertEqual(report["status"], "complete")
            jobs = report["jobs"]
            # No rigid intermediate stages created.
            for omitted in ("tp4.r0.discover", "tp4.r0.capture", "tp4.r1.integrate", "tp4.r1.decide"):
                self.assertNotIn(omitted, jobs)
            # Clean minimal loop: r0.baseline -> r1.optimize -> r1.e2e -> r2.optimize(stop=True) -> r2.e2e -> r2.e2e_full
            self.assertEqual(jobs["tp4.r0.baseline"]["state"], "passed")
            self.assertEqual(jobs["tp4.r1.optimize"]["state"], "passed")
            self.assertEqual(jobs["tp4.r1.e2e"]["state"], "passed")
            self.assertEqual(jobs["tp4.r2.optimize"]["state"], "passed")
            self.assertEqual(jobs["tp4.r2.e2e"]["state"], "passed")
            self.assertEqual(jobs["tp4.r2.e2e_full"]["state"], "passed")
            self.assertNotIn("tp4.r3.optimize", jobs)
            self.assertEqual(report["winners"]["tp4"]["commit_job"], "tp4.r2.optimize")
            self.assertTrue(report["winners"]["tp4"]["final"])

            # Verify stage-scoped prompt is clean (no TASK.md / AGENTS_SLOTS / discover: clutter).
            opt_prompt = (run_dir / "jobs" / "tp4.r1.optimize" / "attempt-1" / "prompt.md").read_text()
            self.assertIn("autonomous optimization round", opt_prompt)
            self.assertNotIn("OPERATOR -> LAYER -> ENGINE CONTRACT", opt_prompt)
            self.assertNotIn("discover: speculation=", opt_prompt)

    def test_autonomous_early_stop_with_no_changes_skips_redundant_e2e(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            repo = td / "model"
            repo.mkdir()
            cfg = self._minimal_autonomous_cfg(repo)
            cfg["simulate_optimize_stop_round"] = 2
            cfg["simulate_optimize_no_changes"] = True
            cfg_path = td / "campaign.json"
            config.write_json(cfg_path, cfg)
            loaded = config.load_config(cfg_path)
            report = Controller(loaded, td / "run", simulate=True, backend=mock.MockBackend()).run()
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["jobs"]["tp4.r2.optimize"]["state"], "passed")
            self.assertNotIn("tp4.r2.e2e", report["jobs"])
            self.assertEqual(report["winners"]["tp4"]["commit_job"], "tp4.r1.optimize")

    def test_flexible_contract_mode_relaxes_template_bureaucracy_but_keeps_trust_boundary(self):
        from e2e_harness import task_contract

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            art = td / "raw.json"
            art.write_text("{}\n")
            smoke = td / "smoke.json"
            config.write_json(smoke, {"passed": True, "workloads": ["w1"]})

            # In flexible mode, task_contract does NOT require 8 hardcoded TASK.md headings or 10 AGENT_SLOTS.
            req_cap = {
                "config": {"gates": {**config.DEFAULT_GATES, "contract_mode": "flexible"}},
                "capabilities": {},
            }
            minimal_contract = {
                "task_id": "freeform-task",
                "workload_ids": ["w1"],
                "recipe_evidence": {"smoke": {"path": str(smoke), "sha256": evidence.file_hash(smoke)}},
            }
            task_contract.validate_task_contract(minimal_contract, "layer", req_cap, td)

            # In flexible mode, serving_opt only enforces the trust boundary (commit + launch/rollback + correctness).
            req_srv = {
                "run_id": "r1",
                "job_id": "tp4.r1.serving_opt",
                "attempt_id": "a1",
                "config_id": "c1",
                "stage": "serving_opt",
                "simulate": True,
                "config": {"gates": {**config.DEFAULT_GATES, "contract_mode": "flexible"}},
            }
            res_srv = {
                "run_id": "r1",
                "job_id": "tp4.r1.serving_opt",
                "attempt_id": "a1",
                "config_id": "c1",
                "status": "ok",
                "simulated": True,
                "correctness_passed": True,
                "candidate_commit": "abc123",
                "launch_argv": ["echo", "start"],
                "rollback_argv": ["echo", "stop"],
                "artifacts": [{"path": str(art), "sha256": evidence.file_hash(art)}],
            }
            evidence.validate_result(res_srv, req_srv, td)

            # Trust boundary is STILL strictly enforced: missing candidate_commit fails even in flexible mode.
            with self.assertRaisesRegex(ValueError, "must commit its changes"):
                evidence.validate_result({**res_srv, "candidate_commit": ""}, req_srv, td)


if __name__ == "__main__":
    unittest.main()
