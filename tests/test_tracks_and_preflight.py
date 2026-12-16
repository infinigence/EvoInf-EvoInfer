from __future__ import annotations

import http.server
import json
import socketserver
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness import accept, cli, config, evidence, mock, preflight  # noqa: E402
from e2e_harness.engine import Controller  # noqa: E402


class _EmptyFrameSSEHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        # Simulate steady 20 ms decode steps where frames 2 and 5 are valid empty-text
        # SSE frames (multi-byte BPE character split across decode steps).
        frames = [
            {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "A"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": ""}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "B"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "C"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": ""}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "D"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "E"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 7}},
        ]
        for idx, frame in enumerate(frames):
            if idx > 1 and frame["choices"]:
                time.sleep(0.020)
            self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class _TCPServer(socketserver.TCPServer):
    allow_reuse_address = True


class V7AcceptImprovementsTests(unittest.TestCase):
    def test_stream_chat_counts_empty_sse_frames_and_avoids_2x_itl_stitch(self):
        with _TCPServer(("127.0.0.1", 0), _EmptyFrameSSEHandler) as srv:
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                site = accept.Site(
                    path=Path("/tmp/site.json"),
                    sha256="0" * 64,
                    name="fixture",
                    server=accept.Server(("echo", "{repo}"), (), port, "/health", 10.0, ()),
                    api=accept.Api(f"http://127.0.0.1:{port}", "fixture-model"),
                    perf=accept.Perf(16, {}, 0, 1, Path("/tmp/p"), Path("/tmp/pl")),
                    matrix=(),
                    memory_argv=(),
                    quality=accept.QualityFiles(Path("/tmp/c"), Path("/tmp/l"), Path("/tmp/j")),
                    gates=dict(config.DEFAULT_GATES),
                    suites={},
                    deployment={},
                )
                res = accept.stream_chat(site, [{"role": "user", "content": "hi"}], 16, {})
                self.assertEqual(res["content"], "ABCDE")
                self.assertEqual(res["empty_frames"], 2)
                # Nonempty-only drops the two empty frames, stitching 2x20ms (~40ms) gaps.
                # All-frame ITL keeps every step at ~20ms, strictly below nonempty_itl_p99.
                self.assertGreater(res["nonempty_itl_p99"], res["itl_p99"] * 1.4)
            finally:
                srv.shutdown()

    def test_coverage_argv_enforces_fallback_rate_and_route_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            script = td / "cov.py"
            script.write_text(
                "import json, sys\n"
                "arm = sys.argv[1]\n"
                "mode = sys.argv[2]\n"
                "if mode == 'ok':\n"
                "    print(json.dumps({'route_hits': {'layer': 42, 'draft': 12}, 'fallbacks': 0, 'total_calls': 54}))\n"
                "else:\n"
                "    print(json.dumps({'route_hits': {'layer': 30}, 'fallbacks': 10, 'total_calls': 40}))\n"
            )
            srv_ok = accept.Server(
                ("echo", "{repo}"),
                (),
                8000,
                "/health",
                10.0,
                (),
                (sys.executable, str(script), "{arm}", "ok"),
            )
            site_ok = accept.Site(
                path=td / "site.json",
                sha256="0" * 64,
                name="fixture",
                server=srv_ok,
                api=accept.Api("http://127.0.0.1:8000", "m"),
                perf=accept.Perf(16, {}, 0, 1, td / "p", td / "pl"),
                matrix=(),
                memory_argv=(),
                quality=accept.QualityFiles(td / "c", td / "l", td / "j"),
                gates=dict(config.DEFAULT_GATES),
                suites={},
                deployment={},
            )
            cov_ok = accept.read_coverage(site_ok, "/repo", "sess", "B", td / "s.log")
            self.assertEqual(cov_ok["route_hits"], {"layer": 42, "draft": 12})
            self.assertEqual(cov_ok["fallback_rate"], 0.0)

            srv_bad = accept.Server(
                ("echo", "{repo}"),
                (),
                8000,
                "/health",
                10.0,
                (),
                (sys.executable, str(script), "{arm}", "bad"),
            )
            site_bad = accept.Site(**{**site_ok.__dict__, "server": srv_bad})
            cov_bad = accept.read_coverage(site_bad, "/repo", "sess", "B", td / "s.log")
            self.assertAlmostEqual(cov_bad["fallback_rate"], 0.25)

            def make_sample(cov, spd):
                return {
                    "output_tokens": 1000,
                    "elapsed_s": 10.0 / spd,
                    "throughput": 100.0 * spd,
                    "ttft_p99_ms": 20.0,
                    "tpot_p99_ms": 4.0 / spd,
                    "peak_memory_gb": 10.0,
                    "error_rate": 0.0,
                    "fallback_rate": cov["fallback_rate"],
                    "route_hits": cov["route_hits"],
                }

            res_ok = {
                "measurements": [
                    {
                        "case_id": "c1",
                        "quality_passed": True,
                        "baseline_samples": [make_sample(cov_ok, 1.0)] * 3,
                        "candidate_samples": [make_sample(cov_ok, 1.1)] * 3,
                    }
                ]
            }
            dec_ok = evidence.compare(res_ok, {**config.DEFAULT_GATES, "max_fallback_rate": 0.0})
            self.assertTrue(dec_ok["accepted"])
            self.assertNotIn("max_fallback_rate", dec_ok["gates_not_enforced"])

            res_bad = {
                "measurements": [
                    {
                        "case_id": "c1",
                        "quality_passed": True,
                        "baseline_samples": [make_sample(cov_ok, 1.0)] * 3,
                        "candidate_samples": [make_sample(cov_bad, 1.1)] * 3,
                    }
                ]
            }
            dec_bad = evidence.compare(res_bad, {**config.DEFAULT_GATES, "max_fallback_rate": 0.0})
            self.assertFalse(dec_bad["accepted"])
            self.assertTrue(any("fallback_rate" in r for r in dec_bad["reasons"]))


class V7StepBreakdownValidationTests(unittest.TestCase):
    def test_step_breakdown_closure_and_idle_bounds(self):
        valid = {
            "basis": "device_trace",
            "total_step_ms": 12.0,
            "unprofiled_step_ms": 10.8,
            "profiler_inflation": 1.11,
            "buckets": {
                "in_layer": 8.0,
                "edge_layers": 1.0,
                "spec_draft": 1.5,
                "out_of_layer_active": 0.5,
                "out_of_layer_host_idle": 1.0,
            },
            "out_of_layer_share": 0.125,
            "host_idle_share": 0.083,
        }
        evidence.validate_step_breakdown(valid)

        non_closing = {**valid, "buckets": {"in_layer": 5.0}}
        with self.assertRaisesRegex(ValueError, "does not close"):
            evidence.validate_step_breakdown(non_closing)

        bad_idle = {**valid, "out_of_layer_share": 0.05, "host_idle_share": 0.10}
        with self.assertRaisesRegex(ValueError, "cannot exceed out_of_layer_share"):
            evidence.validate_step_breakdown(bad_idle)


class V7MultiVariantAndDynamicTrackTests(unittest.TestCase):
    def _base_cfg(self):
        cfg = mock.demo_config()
        cfg["parallel"] = [
            {
                "name": "tp4",
                "world_size": 4,
                "tp": 4,
                "dp": 1,
                "rank_mapping": "4-rank TP group",
                "speculation": "draft_a",
                "layer_variants": [
                    {"id": "linear_mid", "instructions": "Optimize middle linear-attention layers with collectives."},
                    {"id": "sparse_mid", "instructions": "Optimize middle sparse-attention layers with collectives."},
                ],
                "routes": [
                    {"id": "draft_head", "after": ["layer"], "instructions": "Optimize speculative draft head."}
                ],
            }
        ]
        cfg["simulate_retry"] = False
        cfg["simulate_round2_pass"] = True
        cfg["simulate_fast_e2e"] = True
        cfg["budget"].update(
            round_policy="autonomous",
            rounds=1,
            max_rounds=3,
            auto_full=True,
            reprofile_between_rounds=True,
            serving_opt_enabled=True,
            serving_opt_threshold=0.10,
            stage_review={
                "block": False,
                "layer": True,
                "serving_opt": True,
                "max_layer_passes": 2,
                "max_serving_passes": 2,
            },
        )
        return cfg

    def test_full_spiral_kernel_layer_to_serving_host_and_back_with_recapture(self):
        """Exercises all four v7 upgrades in one autonomous 3-round spiral:
        R1: kernel_layer (multi-variant layers + per-variant review) -> reprofile (high host idle)
            -> decide switches to serving_host
        R2: serving_host (serving_opt + review -> serving_opt.p2) -> round -> e2e -> reprofile (low idle)
            -> decide switches back to kernel_layer with re_capture + focus_blocks + focus_layer_variants
        R3: kernel_layer (r3.capture + ONLY focused block/variant) -> integrate -> round -> e2e
            -> decide stop -> e2e_full
        """
        cfg = self._base_cfg()
        cfg["simulate_stage_reviews"] = {
            "tp4.r1.review.layer.sparse_mid": {
                "decision": "continue",
                "next_focus": ["overlap sparse attention prolog across streams"],
            },
            "tp4.r2.review.serving_opt": {
                "decision": "continue",
                "next_focus": ["fuse remaining metadata builders into unified launch"],
            },
            "default": "proceed",
        }
        cfg["simulate_decisions"] = {
            "1": {
                "decision": "continue",
                "next_track": "serving_host",
                "reason": "Reprofile shows host_idle_share 15.8% exceeds 10% threshold",
                "next_focus": ["metadata prep fusion", "skip no-op staged writes"],
            },
            "2": {
                "decision": "continue",
                "next_track": "kernel_layer",
                "re_capture": True,
                "focus_blocks": ["moe"],
                "focus_layer_variants": ["sparse_mid"],
                "reason": "Host idle compressed to 0.8%; bottleneck returned to sparse_mid and moe",
                "next_focus": ["sparse_mid prolog overlap", "moe epilogue fusion"],
            },
            "3": {
                "decision": "stop",
                "reason": "Roofline saturation across all buckets",
                "finalize": True,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg_path = td / "campaign.json"
            config.write_json(cfg_path, cfg)
            loaded = config.load_config(cfg_path)
            run_dir = td / "run"
            report = Controller(loaded, run_dir, backend=mock.MockBackend(), simulate=True).run()

            self.assertEqual(report["status"], "complete")
            jobs = report["jobs"]

            # Round 1: both layer variants ran; ONLY sparse_mid got .p2; route waited for both; reprofile ran.
            self.assertEqual(jobs["tp4.r1.layer.linear_mid"]["state"], "passed")
            self.assertNotIn("tp4.r1.layer.linear_mid.p2", jobs)
            self.assertEqual(jobs["tp4.r1.layer.sparse_mid"]["state"], "passed")
            self.assertEqual(jobs["tp4.r1.layer.sparse_mid.p2"]["state"], "passed")
            self.assertEqual(jobs["tp4.r1.route.draft_head"]["state"], "passed")
            self.assertEqual(jobs["tp4.r1.reprofile"]["state"], "passed")

            # Verify variant-specific prompt instructions were rendered.
            prompt_text = (
                run_dir / "jobs" / "tp4.r1.layer.sparse_mid" / "attempt-1" / "prompt.md"
            ).read_text()
            self.assertIn("Optimize middle sparse-attention layers", prompt_text)

            # Verify r1.decide received latest_reprofile with high host_idle_share.
            r1_dec_req = config.read_json(
                run_dir / "jobs" / "tp4.r1.decide" / "attempt-1" / "request.json"
            )
            self.assertGreater(
                r1_dec_req["decision_context"]["latest_reprofile"]["step_breakdown"]["host_idle_share"],
                0.10,
            )

            # Round 2: serving_host track skipped block/layer/integrate and ran serving_opt + p2!
            self.assertNotIn("tp4.r2.block.moe", jobs)
            self.assertNotIn("tp4.r2.integrate", jobs)
            self.assertEqual(jobs["tp4.r2.serving_opt"]["state"], "passed")
            self.assertEqual(jobs["tp4.r2.review.serving_opt"]["state"], "passed")
            self.assertEqual(jobs["tp4.r2.serving_opt.p2"]["state"], "passed")
            self.assertEqual(jobs["tp4.r2.round"]["state"], "passed")
            self.assertEqual(jobs["tp4.r2.e2e"]["state"], "passed")
            self.assertEqual(jobs["tp4.r2.reprofile"]["state"], "passed")

            # Verify r2.reprofile saw host idle drop near zero.
            r2_reprof = config.read_json(jobs["tp4.r2.reprofile"]["result_path"])
            self.assertLess(r2_reprof["step_breakdown"]["host_idle_share"], 0.02)

            # Round 3: back to kernel_layer with fresh r3.capture + ONLY focused block & variant!
            self.assertEqual(jobs["tp4.r3.capture"]["state"], "passed")
            self.assertEqual(jobs["tp4.r3.block.moe"]["state"], "passed")
            self.assertNotIn("tp4.r3.block.attn", jobs)
            self.assertEqual(jobs["tp4.r3.layer.sparse_mid"]["state"], "passed")
            self.assertNotIn("tp4.r3.layer.linear_mid", jobs)
            self.assertEqual(jobs["tp4.r3.integrate"]["state"], "passed")
            self.assertEqual(jobs["tp4.r3.e2e"]["state"], "passed")
            self.assertEqual(jobs["tp4.r3.e2e_full"]["state"], "passed")

            # Winner finalized on r3.e2e_full.
            self.assertEqual(report["winners"]["tp4"]["job"], "tp4.r3.e2e_full")
            self.assertTrue(report["winners"]["tp4"]["final"])

    def test_serving_host_winner_finalizes_cleanly_on_e2e_full(self):
        """When a serving_host round is the final winner, e2e_full and report.winners resolve its commit."""
        cfg = self._base_cfg()
        cfg["budget"]["max_rounds"] = 2
        cfg["budget"]["stage_review"]["layer"] = False
        cfg["budget"]["stage_review"]["serving_opt"] = False
        cfg["simulate_decisions"] = {
            "1": {
                "decision": "continue",
                "next_track": "serving_host",
                "reason": "Switch to host dispatch track",
                "next_focus": ["fuse metadata prep"],
            },
            "2": {
                "decision": "stop",
                "reason": "Target met",
                "finalize": True,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg_path = td / "campaign.json"
            config.write_json(cfg_path, cfg)
            loaded = config.load_config(cfg_path)
            report = Controller(loaded, td / "run", backend=mock.MockBackend(), simulate=True).run()
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["jobs"]["tp4.r2.e2e_full"]["state"], "passed")
            winner = report["winners"]["tp4"]
            self.assertEqual(winner["job"], "tp4.r2.e2e_full")
            self.assertEqual(winner["commit_job"], "tp4.r2.serving_opt")
            self.assertEqual(winner["track"], "serving_host")
            self.assertTrue(winner["final"])
            self.assertTrue(winner.get("changes"))


class V7PreflightTests(unittest.TestCase):
    def _init_git(self, path: Path) -> str:
        import subprocess

        path.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(path), "init", "-q"], check=True)
        (path / "file.txt").write_text("base\n")
        subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(path),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@localhost",
                "commit",
                "-qm",
                "init",
            ],
            check=True,
        )
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()

    def test_preflight_validates_integrate_commit_and_catches_dirty_or_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ws = td / "model"
            opt = td / "opt"
            head_ws = self._init_git(ws)
            _ = self._init_git(opt)
            art = td / "art.json"
            art.write_text("{}\n")
            out_path = td / "result.json"
            req_path = td / "request.json"
            req = {
                "run_id": "r1",
                "job_id": "tp4.r1.integrate",
                "attempt_id": "a1",
                "config_id": "c1",
                "stage": "integrate",
                "simulate": False,
                "matrix": [{"id": "m1"}],
                "workspace": str(ws),
                "optimizer_workspace": str(opt),
                "output_path": str(out_path),
                "config": {"optimizer": {"kind": "generic"}},
            }
            config.write_json(req_path, req)
            res = {
                "run_id": "r1",
                "job_id": "tp4.r1.integrate",
                "attempt_id": "a1",
                "config_id": "c1",
                "status": "ok",
                "simulated": False,
                "artifacts": [{"path": str(art), "sha256": evidence.file_hash(art)}],
                "correctness_passed": True,
                "candidate_commit": head_ws,
                "routes": [{"name": "r", "fallback_predicate": "default"}],
                "launch_argv": ["echo", "launch"],
                "rollback_argv": ["echo", "rollback"],
            }
            config.write_json(out_path, res)

            # Matching commit + clean git passes with exit code 0!
            self.assertEqual(preflight.check_stage(req_path), [])
            self.assertEqual(cli.main(["preflight", "--request", str(req_path)]), 0)

            # Wrong candidate_commit fails cleanly with exit code 2.
            config.write_json(out_path, {**res, "candidate_commit": "0" * 40})
            errs = preflight.check_stage(req_path)
            self.assertTrue(any("candidate_commit" in e for e in errs))
            self.assertEqual(cli.main(["preflight", "--request", str(req_path)]), 2)

            # Dirty workspace fails cleanly.
            config.write_json(out_path, res)
            (ws / "dirty.txt").write_text("uncommitted\n")
            errs_dirty = preflight.check_stage(req_path)
            self.assertTrue(any("uncommitted changes" in e for e in errs_dirty))



class V7PaperGradeReviewTests(unittest.TestCase):
    def test_capture_and_cell_stages_enforce_real_multilayer_io(self):
        from e2e_harness.agent import STAGE_INSTRUCTIONS

        self.assertIn(">= 3 distinct layers", STAGE_INSTRUCTIONS["capture"])
        self.assertIn("NEVER synthesize random", STAGE_INSTRUCTIONS["capture"])
        for stage in ("block", "layer", "route"):
            self.assertIn("real captured multi-layer", STAGE_INSTRUCTIONS[stage])
            self.assertIn(">=3 layers", STAGE_INSTRUCTIONS[stage])
            self.assertIn("NEVER synthetic random", STAGE_INSTRUCTIONS[stage])

    def test_review_prompt_enforces_paper_grade_standard(self):
        from e2e_harness.agent import OUTPUT_CONTRACT, STAGE_INSTRUCTIONS

        review_prompt = STAGE_INSTRUCTIONS["review"]
        for needle in (
            "PAPER-GRADE TECHNICAL",
            "review_report.md",
            "100% Time-Accounting Closure",
            "Unattributed Residual",
            "Dilution Audit",
            "Empirical Multi-Ceiling Roofline",
            "NEVER use vendor datasheet peaks",
            "tau_launch",
            "Q_meas / Q_algo",
            "E[max_r t_r]",
            "L2 eviction cascades",
            "Failure Taxonomy",
            "Class A",
            "Class B",
            "Falsifiable Hypothesis Cards",
        ):
            self.assertIn(needle, review_prompt)
        self.assertIn("review_report.md", OUTPUT_CONTRACT)

if __name__ == "__main__":
    unittest.main()

