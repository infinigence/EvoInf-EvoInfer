"""e2e acceptance: site config parsing and lint, suites, and the offline --judge-only path."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import random
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness import accept, quality  # noqa: E402
from fakes import FAKE_JUDGE  # noqa: E402

WORDS = ("river harbour lantern winter market copper orchard letter stair window garden bridge "
         "council merchant ledger kettle meadow shadow candle silver thread mirror valley season "
         "village forest engine pocket rumour sailor teacher doctor station signal border tower "
         "quietly slowly carefully suddenly before after under across beyond during while because "
         "carried opened noticed forgot repaired counted followed answered painted borrowed").split()

MATRIX = [{"id": f"bs{bs}-{b}", "batch": bs, "bucket": b} for bs in (1, 4, 8) for b in ("short", "mixed")]


def passage(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n)) + "."


def site_config(**overrides):
    cfg = {
        "name": "fixture",
        "server": {"start_argv": ["serve", "--tree", "{repo}", "--name", "{name}", "--port", "{port}",
                                  "--extra", '{"x": 1}'],
                   "stop_argv": ["stop", "{name}"], "port": 18000, "health_path": "/health",
                   "ready_timeout_s": 5},
        "api": {"base_url": "http://127.0.0.1:{port}", "served_model": "fixture-model"},
        "perf": {"max_tokens": 16, "extra_body": {"temperature": 0, "ignore_eos": True},
                 "warmup_waves": 1, "waves": 3, "pool": "pool.jsonl", "pool_lock": "pool.lock.json"},
        "matrix": MATRIX,
        "quality": {"cases": "cases.jsonl", "lock": "cases.lock.json", "judge": "judge.json"},
        "gates": {"max_quality_drop": 0.10, "max_peak_memory_gb": 260},
        "suites": {"fast": {"matrix": ["bs1-short", "bs8-mixed"], "quality_per_bucket": 4},
                   "full": {"matrix": "all", "quality_per_bucket": "all"}},
    }
    cfg.update(overrides)
    return cfg


# (1 warmup + 3 waves) x (1 + 4 + 8) requests per bucket in one session.
POOL_PER_BUCKET = 4 * 13


def fabricate_pool(root, per_bucket=POOL_PER_BUCKET, extra_rows=()):
    rng = random.Random(2)
    rows = [{"id": f"perf-{bucket}-{i}", "bucket": bucket, "prompt_tokens": 100 + (i * 37) % 300,
             "messages": [{"role": "user", "content": passage(rng, 60) + " Summarise."}]}
            for bucket in ("short", "mixed") for i in range(per_bucket)]
    rows += list(extra_rows)
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    (root / "pool.jsonl").write_bytes(data)
    (root / "pool.lock.json").write_text(json.dumps({
        "pool_sha256": hashlib.sha256(data).hexdigest(),
        "buckets": {"short": {"min": 100, "max": 400}, "mixed": {"min": 100, "max": 400}},
        "chat_template_kwargs": {"thinking": False},
    }))
    return rows


def fabricate(root, site=None, per_bucket=8, judge_mode="ok"):
    fabricate_pool(root)
    rng = random.Random(1)
    rows = []
    for bucket in ("short", "mixed"):
        for i in range(per_bucket):
            category = "open_gen" if i % 4 else "passage_qa"
            text = passage(rng, 120)
            expected = {"type": "rubric", "rubric": "coherent"}
            if category == "passage_qa":
                expected = {"type": "key_facts", "facts": [{"fact": "first words", "evidence": text[:20]}]}
            rows.append({"id": f"{bucket}-{i}", "bucket": bucket, "category": category,
                         "lang": "en", "source": "fabricated",
                         "messages": [{"role": "user", "content": text + "\n\nContinue the scene."}],
                         "input_tokens": 200, "expected": expected})
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    (root / "cases.jsonl").write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    (root / "cases.lock.json").write_text(json.dumps({
        "cases_sha256": sha, "n": {"short": per_bucket, "mixed": per_bucket},
        "buckets": {"short": {"min": 100, "max": 400}, "mixed": {"min": 100, "max": 400}},
        "chat_template_kwargs": {},
        "probe": {"max_tokens": 64, "temperature": 0, "concurrency": 4},
    }))
    (root / "fake_judge.py").write_text(FAKE_JUDGE)
    (root / "judge.json").write_text(json.dumps({
        "argv": [sys.executable, str(root / "fake_judge.py"), judge_mode, str(root / "judge.calls"),
                 "--model", "canned-1", "{prompt}"],
        "model": "canned-1", "batch_size": 8, "parallelism": 2,
    }))
    (root / "site.json").write_text(json.dumps(site or site_config()))
    return rows


def record_run(root, rows, suite, matrix_ids, empty_candidate=False, ttft_a=100.0, ttft_b=100.0):
    run = root / f"run-{suite}"
    (run / "raw").mkdir(parents=True)
    per_bucket = site_config()["suites"][suite]["quality_per_bucket"]
    meta = {"order": "ABBA", "suite": suite, "matrix_cases": matrix_ids,
            "quality_cases": sorted(r["id"] for r in quality.select_suite(rows, per_bucket)),
            "cases_sha256": hashlib.sha256((root / "cases.jsonl").read_bytes()).hexdigest(),
            "pool_sha256": hashlib.sha256((root / "pool.jsonl").read_bytes()).hexdigest()}
    (run / "raw" / "meta.json").write_text(json.dumps(meta))
    for label in ("A1", "A2", "B1", "B2"):
        tps = 1000.0 if label[0] == "A" else 1050.0
        sample = {"output_tokens": 2560, "elapsed_s": 2560 / tps, "throughput": tps,
                  "ttft_p99_ms": ttft_a if label[0] == "A" else ttft_b, "tpot_p99_ms": 10.0,
                  "prompt_tokens": 200, "cached_tokens": 0,
                  "peak_memory_gb": 200.0, "error_rate": None, "fallback_rate": None, "route_hits": None}
        blank = empty_candidate and label[0] == "B"
        outputs = {r["id"]: {"content": "" if blank else passage(random.Random(r["id"]), 80),
                             "reasoning": "", "finish_reason": "stop", "prompt_tokens": 200}
                   for r in rows}
        (run / "raw" / f"{label}.json").write_text(json.dumps({
            "repo": f"/fake/{label[0]}", "samples": {m: [sample] * 3 for m in matrix_ids},
            "outputs": outputs}))
    return run


def run_main(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = accept.main(argv)
    return rc, out.getvalue()


class JudgeOnlyTests(unittest.TestCase):
    def _judge(self, empty=False, suite="full", ttft_a=100.0, ttft_b=100.0, judge_mode="ok"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        rows = fabricate(root, judge_mode=judge_mode)
        ids = [m["id"] for m in MATRIX] if suite == "full" else ["bs1-short", "bs8-mixed"]
        run = record_run(root, rows, suite, ids, empty_candidate=empty, ttft_a=ttft_a,
                         ttft_b=ttft_b)
        rc, _ = run_main(["--site", str(root / "site.json"), "--judge-only", str(run)])
        return (rc, json.loads((run / "quality.json").read_text()),
                json.loads((run / "decision.json").read_text()))

    def test_equivalent_faster_candidate_is_accepted_and_final_on_full(self):
        rc, q, d = self._judge()
        self.assertEqual(rc, 0, d["reasons"])
        self.assertTrue(d["accepted"] and d["final"])
        self.assertEqual(d["suite"], "full")
        self.assertAlmostEqual(d["speedup"], 1.05)
        self.assertEqual(len(q["quality_cases"]), 16)
        self.assertEqual(len(q["pairs"]), 3 * 16)
        self.assertEqual(d["tail"]["ttft"]["geomean"], 1.0)

    def test_unmeasured_error_and_fallback_gates_are_listed_not_passed_as_zero(self):
        rc, _, d = self._judge()
        self.assertEqual(rc, 0, d["reasons"])
        self.assertEqual(d["gates_not_enforced"], {"max_error_rate": "error_rate not measured",
                                                   "max_fallback_rate": "fallback_rate not measured",
                                                   "max_accept_len_shift": "not configured"})

    def test_empty_candidate_outputs_are_rejected_for_quality(self):
        rc, q, d = self._judge(empty=True)
        self.assertEqual(rc, 2)
        self.assertFalse(q["verdict"]["passed"])
        self.assertIn("bs1-short: quality verdict failed", d["reasons"])

    def test_failed_equivalence_is_one_reason_per_case(self):
        rc, q, d = self._judge(empty=True, judge_mode="answer")
        self.assertEqual(rc, 2)
        self.assertEqual((q["verdict"]["r_aa"], q["verdict"]["r_ab"]), (1.0, 0.0))
        self.assertFalse(q["verdict"]["checks"]["equivalence"])
        self.assertEqual([r for r in d["reasons"] if r.startswith("bs1-short:")],
                         ["bs1-short: quality verdict failed"])

    def test_fast_suite_probes_the_stratified_subset_and_is_not_final(self):
        rc, q, d = self._judge(suite="fast")
        self.assertEqual(rc, 0, d["reasons"])
        self.assertTrue(d["accepted"])
        self.assertFalse(d["final"])
        self.assertEqual(d["matrix_cases"], ["bs1-short", "bs8-mixed"])
        # 4 per bucket: 8 cases per bucket are 2 passage_qa + 6 open_gen -> 1 + 3
        self.assertEqual(len(q["quality_cases"]), 8)
        self.assertEqual(sum(i.endswith(("-0", "-4")) for i in q["quality_cases"]), 2)
        self.assertEqual({p["case_id"] for p in q["pairs"]}, set(q["quality_cases"]))

    def test_tail_regression_is_reported_in_the_decision(self):
        rc, _, d = self._judge(ttft_b=110.0)
        self.assertEqual(rc, 2)
        self.assertAlmostEqual(d["tail"]["ttft"]["geomean"], 1.10)
        self.assertIn("geomean ttft_p99_ms ratio 1.1000 exceeds 1 + max_ttft_regression", d["reasons"])

    def test_zero_baseline_tail_rejects_and_writes_null_ratios(self):
        rc, _, d = self._judge(ttft_a=0.0)
        self.assertEqual(rc, 2)
        self.assertEqual(d["tail"]["ttft"]["geomean"], None)
        self.assertEqual(d["tail"]["ttft"]["cases"]["bs1-short"], None)
        self.assertIn("geomean ttft_p99_ms ratio inf exceeds 1 + max_ttft_regression", d["reasons"])

    def test_failed_judge_leaves_its_raw_output_and_no_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fabricate(root, judge_mode="garbage")
            run = record_run(root, rows, "fast", ["bs1-short"])
            with self.assertRaisesRegex(SystemExit, "failed twice.*judge-failure.json"):
                run_main(["--site", str(root / "site.json"), "--judge-only", str(run)])
            failure = json.loads((run / "judge-failure.json").read_text())
            self.assertFalse((run / "quality.json").exists())
        self.assertEqual([r["attempt"] for r in failure["raw_judge"]], [1, 2])
        self.assertEqual(failure["raw_judge"][0]["stdout"], "I think they are the same.\n")
        self.assertEqual(failure["judge"]["model"], "canned-1")

    def test_written_result_records_whether_its_suite_is_final(self):
        for suite, final in (("fast", False), ("full", True)):
            with self.subTest(suite=suite), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                rows = fabricate(root)
                ids = ["bs1-short", "bs8-mixed"]
                run = record_run(root, rows, suite, ids)
                rc, _ = run_main(["--site", str(root / "site.json"), "--judge-only", str(run),
                                  "--write-result", str(root / "result.json")])
                self.assertEqual(rc, 0)
                result = json.loads((root / "result.json").read_text())
                self.assertEqual(result["acceptance"], {"suite": suite, "final": final})


class DecodeLatencyTests(unittest.TestCase):
    def test_three_stalls_move_the_gap_tail_but_not_tpot(self):
        # 256 gaps: p99 is the third-worst gap.
        steady = [i * 0.010 for i in range(257)]
        stalled = [t + 0.030 * sum(t > s for s in (0.5, 1.0, 1.5)) for t in steady]
        tpot, itl = accept.decode_latency(steady, 257)
        stalled_tpot, stalled_itl = accept.decode_latency(stalled, 257)
        self.assertAlmostEqual(tpot, 0.010)
        self.assertAlmostEqual(itl, 0.010)
        self.assertAlmostEqual(stalled_itl, 0.040)
        self.assertAlmostEqual(stalled_tpot, (2.56 + 3 * 0.030) / 256)

    def test_multi_token_chunks_count_tokens_not_chunks(self):
        self.assertAlmostEqual(accept.decode_latency([0.0, 0.03, 0.06], 7)[0], 0.01)
        self.assertEqual(accept.decode_latency([0.5], 1), (0.0, 0.0))


class CampaignRequestTests(unittest.TestCase):
    """--request: the e2e stage of a campaign attempt, as the controller builds and checks it."""

    def _request(self, root, ids, batches):
        from e2e_harness.config import DEFAULT_GATES, digest

        cases = [{"id": i, "batch_size": b, "batch_scope": "global_requests",
                  "length": {"name": i.split("-", 1)[1], "distribution": "uniform",
                             "input_tokens": [256, 256], "output_tokens": 16},
                  "parallel": {"name": "tp8", "world_size": 8}} for i, b in zip(ids, batches)]
        contract = {"model": "fixture-model", "runtime": "discovered-by-campaign"}
        precision = {"id": "precision-validation", "sha256": "ab" * 32, "scope": "task_build",
                     "role": "precision"}
        request = {"run_id": "camp", "job_id": "camp.e2e", "attempt_id": "att-7", "config_id": "cfg-3",
                   "stage": "e2e", "simulate": False, "matrix": cases, "deployment_contract": contract,
                   "skills": {"entries": [precision]}, "config": {"gates": {**DEFAULT_GATES, "min_speedup": 1.02}},
                   "workspace": "/candidate", "baseline_workspace": "/baseline",
                   "request_path": str(root / "job" / "request.json"),
                   "output_path": str(root / "job" / "result.json")}
        request["comparison_ids"] = {c["id"]: digest({"case": c, "deployment": contract})
                                     for c in cases}
        (root / "job").mkdir()
        (root / "job" / "request.json").write_text(json.dumps(request))
        return request

    def test_result_validates_against_the_campaign_request(self):
        from e2e_harness.evidence import validate_result

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fabricate(root)
            ids = ["bs1-short", "bs8-mixed"]
            request = self._request(root, ids, [1, 8])
            run = record_run(root, rows, "full", ids)
            rc, _ = run_main(["--site", str(root / "site.json"), "--judge-only", str(run),
                              "--request", request["request_path"]])
            self.assertEqual(rc, 0)
            result = json.loads(Path(request["output_path"]).read_text())
            validate_result(result, request, run)
            self.assertEqual({m["case_id"]: m["comparison_id"] for m in result["measurements"]},
                             request["comparison_ids"])
            self.assertEqual(result["skill_receipt"], {"precision-validation": "ab" * 32})
            decision = json.loads((run / "decision.json").read_text())
            self.assertEqual(decision["gates"]["min_speedup"], 1.02)
            self.assertIn("accept applies the site's quality contract", decision["notes"][-1])

    def test_request_case_outside_the_site_matrix_is_refused_before_any_server(self):
        for ids, batches in ((["bs8-decode"], [8]), (["bs8-short"], [16])):
            with self.subTest(ids=ids, batches=batches), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                fabricate(root)
                request = self._request(root, ids, batches)
                with self.assertRaisesRegex(SystemExit, "no site matrix entry"):
                    run_main(["--site", str(root / "site.json"), "--request", request["request_path"]])
                self.assertFalse((root / "job" / "accept").exists())

    def test_judge_only_refuses_a_run_of_another_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fabricate(root)
            request = self._request(root, ["bs1-short", "bs8-mixed"], [1, 8])
            run = record_run(root, rows, "full", ["bs1-short"])
            with self.assertRaisesRegex(SystemExit, "different matrix"):
                run_main(["--site", str(root / "site.json"), "--judge-only", str(run),
                          "--request", request["request_path"]])


STUB_SERVER = """\
import hashlib, json, math, os, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# An optional fourth argument names a cache directory that must exist before the server starts.
if len(sys.argv) > 4 and not os.path.isdir(sys.argv[4]):
    sys.exit(f"cache dir {sys.argv[4]} missing at start")

# Verify rounds a speculative decoder would run: the tree ending in "b" accepts 3 tokens a round.
ACCEPT = 3.0 if sys.argv[3].endswith("b") else 2.5
VERIFY = {"calls": 0, "inflight": 0}
LOCK = threading.Lock()

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/metrics":
            text = ("# TYPE engine:spec_verify_calls_total counter\\n"
                    f'engine:spec_verify_calls_total{{model_name="fixture-model"}} {VERIFY["calls"]}\\n'
                    "engine:spec_verify_calls_created 1700000000\\n")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(text.encode())
            return
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        assert body["model"] == "fixture-model" and body["stream"], body
        with LOCK:
            VERIFY["calls"] += math.ceil((body["max_tokens"] - 1) / ACCEPT)
            VERIFY["inflight"] += 1
            inflight = VERIFY["inflight"]
        try:
            self.stream(body, inflight)
        finally:
            with LOCK:
                VERIFY["inflight"] -= 1

    def stream(self, body, inflight):
        seed = hashlib.sha256(json.dumps(body["messages"]).encode()).hexdigest()
        with open(sys.argv[2], "a") as log:
            log.write(json.dumps({"messages": body["messages"], "max_tokens": body["max_tokens"],
                                  "inflight": inflight}) + "\\n")
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for i in range(body["max_tokens"]):
            delta = {"content": f"{seed[i % 60:i % 60 + 4]} "}
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': delta}]})}\\n\\n".encode())
        done = {"choices": [{"delta": {}, "finish_reason": "length"}]}
        usage = {"choices": [], "usage": {"completion_tokens": body["max_tokens"], "prompt_tokens": 7,
                                          "prompt_tokens_details": {"cached_tokens": 0}}}
        for item in (done, usage):
            self.wfile.write(f"data: {json.dumps(item)}\\n\\n".encode())
        self.wfile.write(b"data: [DONE]\\n\\n")

class Server(ThreadingHTTPServer):
    request_queue_size = 128  # a wave opens batch-many connections at once; the default backlog is 5

Server(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


class RunPathTests(unittest.TestCase):
    def test_fast_suite_against_a_stub_server_records_suite_and_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stub_server.py").write_text(STUB_SERVER)
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            log = root / "sessions.log"
            cfg = site_config(
                server={"start_argv": [sys.executable, str(root / "stub_server.py"), "{port}",
                                       str(root / "requests.jsonl"), "{repo}"],
                        "stop_argv": [sys.executable, "-c",
                                      f"open({str(log)!r}, 'a').write('stop {{name}}\\n')"],
                        "port": port, "ready_timeout_s": 30},
                memory={"argv": [sys.executable, "-c", "print(1024); print(3072)"]},
            )
            fabricate(root, site=cfg)
            out = root / "run"
            rc, printed = run_main(["--site", str(root / "site.json"), "--suite", "fast",
                                    "--baseline-repo", "/trees/a", "--candidate-repo", "/trees/b",
                                    "--out", str(out)])
            meta = json.loads((out / "raw" / "meta.json").read_text())
            decision = json.loads((out / "decision.json").read_text())
            b1 = json.loads((out / "raw" / "B1.json").read_text())
            stops = log.read_text().split("\n")[:-1]
        self.assertIn(rc, (0, 2), printed)
        self.assertEqual(meta["suite"], "fast")
        self.assertEqual(meta["matrix_cases"], ["bs1-short", "bs8-mixed"])
        self.assertEqual(len(meta["quality_cases"]), 8)
        self.assertEqual(sorted(b1["outputs"]), meta["quality_cases"])
        self.assertEqual(b1["repo"], "/trees/b")
        self.assertEqual([len(b1["samples"][m]) for m in meta["matrix_cases"]], [3, 3])
        self.assertEqual(b1["samples"]["bs8-mixed"][0]["output_tokens"], 8 * 16)
        self.assertEqual(b1["samples"]["bs8-mixed"][0]["peak_memory_gb"], 3.0)
        self.assertFalse(decision["final"])
        self.assertTrue(decision["quality"]["passed"])
        self.assertNotIn("max_peak_memory_gb", decision["gates_not_enforced"])
        self.assertEqual(b1["samples"]["bs8-mixed"][0]["error_rate"], None)
        self.assertEqual(decision["notes"], [])
        self.assertEqual(stops, [f"stop fixture-ab-{label}" for label in
                                 ("a1", "a1", "b1", "b1", "b2", "b2", "a2", "a2")])

    def test_no_perf_prompt_is_sent_twice_in_a_session_or_shared_with_the_quality_probe(self):
        """r2 resent one prompt per bucket every wave, so the prefix cache served wave 2 onwards."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stub_server.py").write_text(STUB_SERVER)
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            cfg = site_config(server={"start_argv": [sys.executable, str(root / "stub_server.py"), "{port}",
                                                     str(root / "requests.jsonl"), "{repo}"],
                                      "port": port, "ready_timeout_s": 30})
            rows = fabricate(root, site=cfg)
            out = root / "run"
            run_main(["--site", str(root / "site.json"), "--suite", "fast", "--baseline-repo", "/a",
                      "--candidate-repo", "/b", "--out", str(out)])
            sent = [json.loads(line) for line in (root / "requests.jsonl").read_text().splitlines()]
            b1 = json.loads((out / "raw" / "B1.json").read_text())
        perf = [json.dumps(r["messages"]) for r in sent if r["max_tokens"] == 16]
        quality_prompts = {json.dumps(r["messages"]) for r in rows}
        # fast = bs1-short + bs8-mixed: 4 sessions x (1 warmup + 3 waves) x (1 + 8) requests.
        self.assertEqual(len(perf), 4 * 4 * 9)
        sessions = [perf[i * 36:(i + 1) * 36] for i in range(4)]
        for session in sessions:
            self.assertEqual(len(set(session)), len(session))
        self.assertEqual([sorted(s) for s in sessions[1:]], [sorted(sessions[0])] * 3)
        self.assertFalse(set(perf) & quality_prompts)
        timed = b1["samples"]["bs8-mixed"][0]
        self.assertEqual((timed["prompt_tokens"], timed["cached_tokens"]), (8 * 7, 0))
        self.assertEqual([(r["prompt_tokens"], r["cached_tokens"]) for r in timed["requests"]], [(7, 0)] * 8)

    def test_bs1_waves_carry_accept_length_and_round_cost_from_the_verify_counter(self):
        """r2 timed bs=1 by tokens/s alone, so a lower accept length read as a slower kernel."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stub_server.py").write_text(STUB_SERVER)
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            cfg = site_config(server={"start_argv": [sys.executable, str(root / "stub_server.py"), "{port}",
                                                     str(root / "requests.jsonl"), "{repo}"],
                                      "port": port, "ready_timeout_s": 30},
                              gates={"max_quality_drop": 0.10, "speed_metric": "round_ms",
                                     "max_accept_len_shift": 0.1})
            fabricate(root, site=cfg)
            out = root / "run"
            run_main(["--site", str(root / "site.json"), "--suite", "fast", "--baseline-repo", "/a",
                      "--candidate-repo", "/b", "--out", str(out)])
            a1 = json.loads((out / "raw" / "A1.json").read_text())
            b1 = json.loads((out / "raw" / "B1.json").read_text())
            decision = json.loads((out / "decision.json").read_text())
        # 16 tokens: the first comes from prefill, the other 15 from ceil(15 / accept) rounds.
        self.assertEqual([s["accept_len"] for s in a1["samples"]["bs1-short"]], [2.5] * 3)
        self.assertEqual([s["accept_len"] for s in b1["samples"]["bs1-short"]], [3.0] * 3)
        sample = b1["samples"]["bs1-short"][0]
        self.assertEqual(sample["requests"][0]["verify_calls"], 5)
        self.assertAlmostEqual(sample["round_ms"], sample["requests"][0]["tpot_ms"] * 15 / 5)
        self.assertEqual(b1["samples"]["bs8-mixed"][0]["accept_len"], None)
        self.assertAlmostEqual(decision["case_metrics"]["bs1-short"]["accept_len"]["ratio"], 1.2)
        self.assertEqual(decision["case_metrics"]["bs8-mixed"]["accept_len"], None)
        self.assertEqual(decision["speed_metric"], "round_ms")
        self.assertIn("bs1-short: accept length ratio 1.2000 outside 1 +/- max_accept_len_shift",
                      decision["reasons"])
        self.assertIn("bs8-mixed: speed metric round_ms not measured", decision["reasons"])

    def test_per_request_sse_spec_telemetry_measures_round_ms_for_batched_waves(self):
        # Extract per-request spec_verify_ct / spec_accept_length from nested extension chunks.
        chunk = {
            "id": "cmpl-1",
            "choices": [],
            "ext": {
                "spec_tokens_details": {
                    "spec_verify_ct": 170,
                    "spec_accept_length": 3.01,
                }
            },
        }
        parsed = accept._extract_spec_fields(chunk)
        self.assertEqual(parsed, {"verify_calls": 170.0, "accept_len": 3.01})

        # Batched multi-DP wave (batch=4, calls_before=None) computes exact round_ms from per-request telemetry.
        results = [
            {"tokens": 512, "tpot": 0.004, "verify_calls": 170.0, "accept_len": 3.01},
            {"tokens": 512, "tpot": 0.005, "verify_calls": 170.0, "accept_len": 3.01},
            {"tokens": 512, "tpot": 0.0045, "verify_calls": 170.0, "accept_len": 3.01},
            {"tokens": 512, "tpot": 0.0045, "verify_calls": 170.0, "accept_len": 3.01},
        ]
        st = accept.spec_stats(results, calls_before=None, calls_after=None, allow_batch=False)
        self.assertAlmostEqual(st["verify_calls"], 170.0)
        self.assertAlmostEqual(st["accept_len"], 3.01)
        self.assertAlmostEqual(st["round_ms"], 0.0045 * 511 * 1000.0 / 170.0, places=4)

    def test_quality_probe_runs_at_the_suite_concurrency_not_the_lock_default(self):
        """r2 probed quality at concurrency 32 only, never at the bs=1 the suite times."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stub_server.py").write_text(STUB_SERVER)
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            cfg = site_config(server={"start_argv": [sys.executable, str(root / "stub_server.py"), "{port}",
                                                     str(root / "requests.jsonl"), "{repo}"],
                                      "port": port, "ready_timeout_s": 30},
                              suites={"fast": {"matrix": ["bs1-short"], "quality_per_bucket": 4,
                                               "quality_concurrency": 1},
                                      "full": {"matrix": "all", "quality_per_bucket": "all"}})
            fabricate(root, site=cfg)
            out = root / "run"
            run_main(["--site", str(root / "site.json"), "--suite", "fast", "--baseline-repo", "/a",
                      "--candidate-repo", "/b", "--out", str(out)])
            sent = [json.loads(line) for line in (root / "requests.jsonl").read_text().splitlines()]
            meta = json.loads((out / "raw" / "meta.json").read_text())
        quality = [r["inflight"] for r in sent if r["max_tokens"] == 64]
        self.assertEqual(len(quality), 4 * 8)
        self.assertEqual(max(quality), 1)
        self.assertEqual(meta["probe"]["concurrency"], 1)

    def test_each_arm_starts_on_its_own_cache_dir_created_before_start(self):
        """r2 sessions shared one compile cache, so B started on A's warmed kernels."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stub_server.py").write_text(STUB_SERVER)
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            log = root / "sessions.log"
            cache = str(root / "cache" / "{arm}" / "jit")
            cfg = site_config(server={"start_argv": [sys.executable, str(root / "stub_server.py"), "{port}",
                                                     str(root / "requests.jsonl"), "{repo}", cache],
                                      "stop_argv": [sys.executable, "-c",
                                                    f"open({str(log)!r}, 'a').write('{{name}} {{arm}}\\n')"],
                                      "arm_dirs": [cache], "port": port, "ready_timeout_s": 30},
                              suites={"fast": {"matrix": ["bs1-short"], "quality_per_bucket": 4},
                                      "full": {"matrix": "all", "quality_per_bucket": "all"}})
            fabricate(root, site=cfg)
            rc, printed = run_main(["--site", str(root / "site.json"), "--suite", "fast", "--baseline-repo",
                                    "/a", "--candidate-repo", "/b", "--out", str(root / "run")])
            stops = log.read_text().split("\n")[:-1]
            made = sorted(str(p.relative_to(root)) for p in (root / "cache").glob("*/jit"))
        self.assertIn(rc, (0, 2), printed)
        self.assertEqual(made, ["cache/A/jit", "cache/B/jit"])
        self.assertEqual(stops[::2], ["fixture-ab-a1 A", "fixture-ab-b1 B", "fixture-ab-b2 B",
                                      "fixture-ab-a2 A"])

    def test_ready_timeout_comes_from_the_site_not_the_900s_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fabricate(root, site=site_config(server={
                "start_argv": [sys.executable, "-c", "import time; time.sleep(60)", "{repo}"],
                "port": 9, "ready_timeout_s": 2}))
            site = accept.load_site(root / "site.json")
            proc = subprocess.Popen(site.server.render(site.server.start_argv, "/a", "x", "A"))
            started = time.time()
            try:
                with self.assertRaisesRegex(RuntimeError, "unhealthy after 2s"):
                    accept.wait_healthy(site, proc, root / "log")
            finally:
                proc.kill()
                proc.wait()
        self.assertLess(time.time() - started, 30)

    def test_every_session_sends_the_same_prompts_and_none_twice_within_a_session(self):
        from e2e_harness import perf_pool

        pool = [{"id": f"p{i}", "bucket": "long", "prompt_tokens": 95_000 + 400 * i, "messages": []}
                for i in range(24)]
        entry = accept.MatrixEntry("bs1-long", 1, "long")
        planned = perf_pool.plan(pool, [entry], 2, 4)
        ids = {s: [r["id"] for w in planned[s]["bs1-long"] for r in w] for s in planned}
        self.assertEqual(sorted(ids), ["A1", "A2", "B1", "B2"])
        self.assertEqual(ids["A1"], ids["B1"])
        self.assertEqual(ids["A1"], ids["B2"])
        self.assertEqual(ids["A1"], ids["A2"])
        self.assertEqual(len(set(ids["A1"])), 6)
        self.assertEqual(perf_pool.plan(pool[::-1], [entry], 2, 4), planned)


class PerfPoolLintTests(unittest.TestCase):
    def _problems(self, pool_rows=POOL_PER_BUCKET, extra_rows=()):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        fabricate(root)
        quality_rows = [json.loads(line) for line in (root / "cases.jsonl").read_text().splitlines()]
        fabricate_pool(root, pool_rows, [dict(r, id="dup-" + r["id"]) for r in quality_rows[:1]]
                       if extra_rows == "quality" else extra_rows)
        site = accept.load_site(root / "site.json")
        try:
            accept.prepare(site)
        except SystemExit as exc:
            return str(exc)
        return ""

    def test_pool_smaller_than_one_session_of_waves_times_batch_is_refused(self):
        problems = self._problems(pool_rows=POOL_PER_BUCKET - 1)
        self.assertIn(f"bucket short: pool has {POOL_PER_BUCKET - 1} prompts, a session needs "
                      f"{POOL_PER_BUCKET}", problems)
        self.assertEqual(self._problems(), "")

    def test_pool_prompt_that_is_also_a_quality_case_is_refused(self):
        self.assertIn("prompt is also a quality case", self._problems(extra_rows="quality"))


class SiteTests(unittest.TestCase):
    def _load(self, cfg, per_bucket=8):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        fabricate(root, site=cfg, per_bucket=per_bucket)
        return accept.load_site(root / "site.json")

    def test_placeholders_render_and_json_braces_survive(self):
        site = self._load(site_config())
        self.assertEqual(site.server.render(site.server.start_argv, "/trees/b", "fixture-ab-b1", "B"),
                         ["serve", "--tree", "/trees/b", "--name", "fixture-ab-b1", "--port", "18000",
                          "--extra", '{"x": 1}'])
        self.assertEqual(site.api.base_url, "http://127.0.0.1:18000")
        self.assertEqual(site.gates["repeats"], 3)
        self.assertEqual(site.gates["max_case_tail_regression"], 0.15)
        self.assertEqual(site.quality.cases.name, "cases.jsonl")
        self.assertTrue(site.quality.cases.is_absolute())

    def test_example_site_parses(self):
        site = accept.load_site(ROOT / "examples" / "accept-site.example.json")
        self.assertEqual(sorted(site.suites), ["fast", "full"])
        self.assertTrue(site.memory_argv)

    def test_invalid_sites_are_refused_with_the_field(self):
        cases = {
            "suites.full": {"suites": {"fast": {"matrix": "all", "quality_per_bucket": 4},
                                       "full": {"matrix": "all", "quality_per_bucket": 4}}},
            "must define fast": {"suites": {"full": {"matrix": "all", "quality_per_bucket": "all"}}},
            "unknown gate": {"gates": {"max_tpot_regresion": 0.03}},
            "gates.repeats": {"gates": {"repeats": 2}},
            "may not set": {"perf": {"max_tokens": 16, "extra_body": {"model": "x"}}},
            "through {repo}": {"server": {"start_argv": ["serve"], "port": 1}},
            "server.arm_dirs": {"server": {"start_argv": ["serve", "{repo}"], "port": 1,
                                           "arm_dirs": ["/cache/shared"]}},
            "list of distinct matrix ids": {"suites": {
                "fast": {"matrix": ["bs2-short"], "quality_per_bucket": 4},
                "full": {"matrix": "all", "quality_per_bucket": "all"}}},
        }
        for message, override in cases.items():
            with self.subTest(message), self.assertRaisesRegex(accept.SiteError, message):
                self._load(site_config(**override))

    def test_lint_needs_a_satisfiable_quality_quota(self):
        site = self._load(site_config(suites={
            "fast": {"matrix": "all", "quality_per_bucket": 6},
            "full": {"matrix": "all", "quality_per_bucket": "all"}}), per_bucket=5)
        prepared_rows = [json.loads(line) for line in site.quality.cases.read_text().splitlines()]
        lock = json.loads(site.quality.lock.read_text())
        self.assertEqual(accept.lint_site(site, prepared_rows, lock), [
            "suite fast: bucket mixed has 5 cases, quality_per_bucket is 6",
            "suite fast: bucket short has 5 cases, quality_per_bucket is 6",
        ])
        with self.assertRaisesRegex(SystemExit, "lint failed"):
            accept.prepare(site)

    def test_lint_cli_prints_suite_counts(self):
        site = self._load(site_config())
        rc, out = run_main(["--site", str(site.path), "--lint"])
        self.assertEqual(rc, 0)
        self.assertIn("suite fast: matrix ['bs1-short', 'bs8-mixed']; quality_per_bucket 4; 8 probe cases "
                      "{'mixed/open_gen': 3, 'mixed/passage_qa': 1, 'short/open_gen': 3, "
                      "'short/passage_qa': 1}", out)

    def test_judge_that_cannot_start_is_refused_before_any_server(self):
        site = self._load(site_config())
        judge = json.loads(site.quality.judge.read_text())
        judge["argv"][0] = "/nonexistent/host/agent-cli"
        site.quality.judge.write_text(json.dumps(judge))
        with self.assertRaisesRegex(ValueError, "judge argv\\[0\\] '/nonexistent/host/agent-cli'"):
            accept.prepare(site)


if __name__ == "__main__":
    unittest.main()
