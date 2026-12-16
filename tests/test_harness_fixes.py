"""Regression tests for the harness robustness fixes (CPU only, no GPU)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness import agent  # noqa: E402
from e2e_harness.blocks import frozen_task_ids, tuning_capabilities  # noqa: E402
from e2e_harness.config import DEFAULT_GATES, digest, normalize_gates  # noqa: E402
from e2e_harness.task_contract import bench_problems  # noqa: E402
from e2e_harness.evidence import (  # noqa: E402
    _coerce_skill_receipt,
    compare,
    validate_capture_module,
    validate_result,
)

from e2e_harness.engine import Controller  # noqa: E402
from e2e_harness.mock import demo_config  # noqa: E402
from e2e_harness.startup import check_agent_commands  # noqa: E402
from e2e_harness.skills import freeze_skills  # noqa: E402

RUN = ROOT / "harness" / "run.py"


class ReceiptAndCaptureTests(unittest.TestCase):
    def test_receipt_accepts_dict_and_list(self):
        self.assertEqual(_coerce_skill_receipt({"a": "1"}), {"a": "1"})
        self.assertEqual(
            _coerce_skill_receipt([{"id": "a", "sha256": "1"}, {"id": "b", "sha256": "2"}]),
            {"a": "1", "b": "2"},
        )
        with self.assertRaises(ValueError):
            _coerce_skill_receipt([{"id": "a"}])

    def test_capture_module_kv_rules(self):
        base = {
            "phase": "decode",
            "name": "layers.0.router",
            "dtype": "fp32",
            "kv_layout": "n/a",
            "rank": 0,
            "actual_m": 8,
            "padded_m": 8,
        }
        validate_capture_module(base)  # router rows need no KV lengths
        with self.assertRaises(ValueError):
            validate_capture_module({**base, "kv_layout": "paged_fp8"})
        validate_capture_module(
            {**base, "kv_layout": "paged_fp8", "kv_length_min": 1, "kv_length_max": 4096}
        )

    def test_receipt_rejection_names_the_digest_that_differs(self):
        """The rejection printed the receipt's dict keys, so a receipt carrying the right ids and
        a wrong digest failed with a message that read as correct. The stage could only guess
        which digest it had got wrong, and the run died 3h34m later with nothing on disk that
        named the field."""
        request = {
            "run_id": "r", "job_id": "j", "attempt_id": "a", "config_id": "c", "simulate": False,
            "skills": {"entries": [{"id": "precision-validation", "sha256": "aa" * 32}]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "evidence.json"
            artifact.write_text("{}")
            result = {
                "run_id": "r", "job_id": "j", "attempt_id": "a", "config_id": "c",
                "status": "ok", "simulated": False,
                "artifacts": [
                    {"path": str(artifact), "sha256": hashlib.sha256(b"{}").hexdigest()}
                ],
                "skill_receipt": {"precision-validation": "bb" * 32},
            }
            with self.assertRaises(ValueError) as caught:
                validate_result(result, request, Path(tmp))
        message = str(caught.exception)
        self.assertIn("precision-validation", message)
        self.assertIn(("aa" * 32)[:12], message)
        self.assertIn(("bb" * 32)[:12], message)


class FrozenTaskIdTests(unittest.TestCase):
    def _caps(self):
        discovered = {
            "capabilities": {"layer": {"supported": True, "task_ids": ["l1", "l2", "l3"]}},
            "block_plan": {"blocks": [{"id": "moe", "supported": True, "task_ids": ["t-moe"]}]},
        }
        cfg = {"selection": {"min_e2e_share": 0.05, "max_blocks": 4}}
        return tuning_capabilities(discovered, cfg, {"block_shares": {"moe": 0.5}})

    def test_frozen_task_ids_accepts_capture_subset(self):
        captured = {"task_contracts": {"layer": [{"task_id": "l2"}]}}
        self.assertEqual(frozen_task_ids(self._caps(), captured, "layer"), {"l2"})

    def test_frozen_task_ids_rejects_foreign_id(self):
        captured = {"task_contracts": {"block:moe": [{"task_id": "zzz"}]}}
        self.assertEqual(frozen_task_ids(self._caps(), captured, "block:moe"), {"t-moe"})


class SampleValidationTests(unittest.TestCase):
    def _sample(self, throughput, output_tokens, elapsed=2.0, **extra):
        sample = {
            "output_tokens": output_tokens,
            "elapsed_s": elapsed,
            "throughput": throughput,
            "ttft_p99_ms": 100.0,
            "tpot_p99_ms": 10.0,
            "peak_memory_gb": 100.0,
            "error_rate": 0.0,
            "fallback_rate": 0.0,
        }
        sample.update(extra)
        return sample

    def test_prompt_states_the_commit_rule_the_controller_enforces(self):
        """Discover spent 31 minutes and lost the attempt to one uncommitted doc the prompt
        invited: it said edits belong in the private snapshots and never said to commit them."""
        cfg = json.loads((ROOT / "examples" / "campaign.example.json").read_text())
        cfg["cell"]["preflight"]["task_sections"] = ["Objective"]
        prompt = agent.prompt_for({
            "stage": "discover", "job_id": "j", "request_path": "/tmp/r.json", "simulate": False,
            "cleanup_manifest": "/tmp/c.json", "hardware_instructions": "NVIDIA.",
            "optimizer_instructions": "opt.", "optimizer_result_contract": "contract.",
            "config": cfg, "parallel": cfg["parallel"][0],
        })
        self.assertIn("PRIVATE snapshots", prompt)
        self.assertIn("Commit everything you write inside either snapshot", prompt)
        self.assertIn("uncommitted", prompt)

    def test_prompt_forbids_writing_the_model_snapshot_on_a_benchmark_stage(self):
        """A baseline attempt committed 6710 lines of its own evidence into the model snapshot
        and the controller discarded all 4445 s as 'benchmark stage changed frozen code'. The
        prompt had invited exactly that, so the wording has to follow the stage."""
        cfg = json.loads((ROOT / "examples" / "campaign.example.json").read_text())
        cfg["cell"]["preflight"]["task_sections"] = ["Objective"]

        def prompt(stage):
            return agent.prompt_for({
                "stage": stage, "job_id": "j", "request_path": "/tmp/r.json",
                "simulate": False, "cleanup_manifest": "/tmp/c.json",
                "hardware_instructions": "NVIDIA.", "optimizer_instructions": "opt.",
                "optimizer_result_contract": "contract.", "config": cfg,
                "parallel": cfg["parallel"][0],
            })

        for stage in ("baseline", "round", "e2e"):
            text = prompt(stage)
            self.assertIn("PRIVATE snapshots", text)
            self.assertIn("must be byte-identical when the stage ends", text)
            self.assertNotIn("Commit everything you write inside either snapshot", text)
        for stage in ("discover", "block"):
            text = prompt(stage)
            self.assertIn("Commit everything you write inside either snapshot", text)
            self.assertNotIn("must be byte-identical when the stage ends", text)

    def test_prompt_pins_the_receipt_digest_source(self):
        """The receipt is checked against the manifest's own digests, so an agent that hashes its
        entrypoint instead produces a receipt whose ids all match and whose digests all differ.
        That is the failure the check above cannot describe on its own, so the prompt has to name
        the source rather than let the agent choose one."""
        cfg = json.loads((ROOT / "examples" / "campaign.example.json").read_text())
        cfg["cell"]["preflight"]["task_sections"] = ["Objective"]
        prompt = agent.prompt_for({
            "stage": "discover", "job_id": "j", "request_path": "/tmp/r.json", "simulate": False,
            "cleanup_manifest": "/tmp/c.json", "hardware_instructions": "NVIDIA.",
            "optimizer_instructions": "opt.", "optimizer_result_contract": "contract.",
            "config": cfg, "parallel": cfg["parallel"][0],
        })
        self.assertIn("copying each", prompt)
        self.assertIn("request.skills_manifest", prompt)
        self.assertIn("hash an entrypoint, file or directory yourself", prompt)

    def test_integrate_prompt_scopes_the_guardrail_profile(self):
        """The agent read the campaign's min_speedup 1.01 as applying to its own mtp-off parity
        guardrail, whose correct expectation is 1.0, concluded that its own control had failed and
        re-ran a measurement it had already recorded. 2h51m of a 27.8-hour run went to a gate that
        never applied to the arm being measured."""
        cfg = json.loads((ROOT / "examples" / "campaign.example.json").read_text())
        cfg["cell"]["preflight"]["task_sections"] = ["Objective"]
        prompt = agent.prompt_for({
            "stage": "integrate", "job_id": "j", "request_path": "/tmp/r.json", "simulate": False,
            "cleanup_manifest": "/tmp/c.json", "hardware_instructions": "NVIDIA.",
            "optimizer_instructions": "opt.", "optimizer_result_contract": "contract.",
            "config": cfg, "parallel": cfg["parallel"][0],
        })
        self.assertIn("A guardrail profile measured for", prompt)
        self.assertIn("not something that must clear min_speedup", prompt)
        self.assertIn("never re-run it to chase", prompt)

    def _request(self, stage, case, deployment, repeats=3):
        return {
            "run_id": "r",
            "job_id": "j",
            "attempt_id": "a",
            "config_id": "c",
            "simulate": False,
            "stage": stage,
            "skills": {"entries": []},
            "matrix": [case],
            "deployment_contract": deployment,
            "config": {"gates": {"repeats": repeats}},
            "block_plan": {"blocks": []},
            "capabilities": {},
        }

    def _validate(self, request, result, tmp):
        artifact = Path(tmp) / "evidence.json"
        artifact.write_text("{}")
        result["artifacts"] = [{"path": str(artifact), "sha256": __import__("hashlib").sha256(b"{}").hexdigest()}]
        result.setdefault("share_evidence", result["artifacts"][0])
        validate_result(result, request, Path(tmp))
        return result

    def test_baseline_accepts_wave_total_tokens(self):
        case = {"id": "bs1-short", "batch_size": 1}
        deployment = {"model": "x"}
        req = self._request("baseline", case, deployment)
        cid = digest({"case": case, "deployment": deployment})
        sample = self._sample(throughput=64.0, output_tokens=128, total_output_tokens=128, elapsed=2.0)
        result = {
            "run_id": "r",
            "job_id": "j",
            "attempt_id": "a",
            "config_id": "c",
            "status": "ok",
            "simulated": False,
            "block_shares": {},
            "measurements": [
                {"case_id": "bs1-short", "comparison_id": cid, "quality_passed": True, "samples": [dict(sample) for _ in range(3)]}
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            self._validate(req, result, tmp)

    def _e2e_result(self, quality_passed=True):
        case = {"id": "bs1-short", "batch_size": 1}
        deployment = {"model": "x"}
        req = self._request("e2e", case, deployment)
        cid = digest({"case": case, "deployment": deployment})
        baseline = self._sample(throughput=64.0, output_tokens=128, elapsed=2.0)
        candidate = self._sample(
            throughput=66.0,
            output_tokens=132,
            elapsed=2.0,
            route_hits={"r-moe": 2, "r-dsa": 1},
        )
        result = {
            "run_id": "r",
            "job_id": "j",
            "attempt_id": "a",
            "config_id": "c",
            "status": "ok",
            "simulated": False,
            "measurements": [
                {
                    "case_id": "bs1-short",
                    "comparison_id": cid,
                    "quality_passed": quality_passed,
                    "order": "ABBA",
                    "baseline_samples": [dict(baseline) for _ in range(3)],
                    "candidate_samples": [dict(candidate) for _ in range(3)],
                }
            ],
        }
        return req, result

    def _gates(self):
        return {
            "min_speedup": 1.01,
            "max_case_regression": 0.03,
            "max_quality_drop": 0.10,
            "max_error_rate": 0.0,
            "max_fallback_rate": 0.0,
            "max_cv": 0.05,
            "max_peak_memory_gb": 180.0,
            "max_tpot_regression": 0.03,
            "max_ttft_regression": 0.05,
        }

    def test_e2e_accepts_route_hits_dict(self):
        req, result = self._e2e_result()
        with tempfile.TemporaryDirectory() as tmp:
            self._validate(req, result, tmp)

    def test_failed_quality_is_a_rejection_not_malformed_evidence(self):
        req, result = self._e2e_result(quality_passed=False)
        with tempfile.TemporaryDirectory() as tmp:
            self._validate(req, result, tmp)
        decision = compare(result, self._gates())
        self.assertFalse(decision["accepted"])
        self.assertIn("bs1-short: quality verdict failed", decision["reasons"])

    def test_passing_quality_leaves_decision_to_perf(self):
        req, result = self._e2e_result(quality_passed=True)
        decision = compare(result, self._gates())
        self.assertTrue(decision["accepted"], decision["reasons"])

    def test_quality_passed_must_be_a_bool(self):
        req, result = self._e2e_result(quality_passed="yes")
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "quality_passed"):
            self._validate(req, result, tmp)

    def test_memory_gate_applies_only_when_configured(self):
        req, result = self._e2e_result(quality_passed=True)
        for sample in result["measurements"][0]["candidate_samples"]:
            sample["peak_memory_gb"] = 5000.0
        unset = compare(result, {**self._gates(), "max_peak_memory_gb": None})
        self.assertTrue(unset["accepted"], unset["reasons"])
        capped = compare(result, self._gates())
        self.assertIn("bs1-short: peak_memory_gb exceeds max_peak_memory_gb", capped["reasons"])
        self.assertIsNone(normalize_gates(dict(DEFAULT_GATES))["max_peak_memory_gb"])

    def test_memory_sampler_that_never_read_is_a_listed_gap_not_a_zero_gb_pass(self):
        from e2e_harness.accept import MemorySampler

        sampler = MemorySampler([sys.executable, "-c", "raise SystemExit(1)"])
        sampler.start()
        sampler.join(timeout=0.5)
        sampler.stop.set()
        sampler.join(timeout=15)
        self.assertIsNone(sampler.peak)
        req, result = self._e2e_result(quality_passed=True)
        for sample in result["measurements"][0]["candidate_samples"]:
            sample["peak_memory_gb"] = None
        with tempfile.TemporaryDirectory() as tmp:
            self._validate(req, result, tmp)
        decision = compare(result, self._gates())
        self.assertEqual(decision["gates_not_enforced"]["max_peak_memory_gb"], "peak_memory_gb not measured")
        self.assertNotIn("max_error_rate", decision["gates_not_enforced"])


class CacheHitGateTests(unittest.TestCase):
    def _result(self, cached):
        def sample(cached_tokens):
            return {"throughput": 100.0, "ttft_p99_ms": 100.0, "tpot_p99_ms": 10.0, "error_rate": None,
                    "fallback_rate": None, "peak_memory_gb": None, "prompt_tokens": 1000,
                    "cached_tokens": cached_tokens}

        return {"measurements": [{"case_id": "bs1-ctx10k", "quality_passed": True,
                                  "baseline_samples": [sample(cached)] * 3,
                                  "candidate_samples": [sample(cached)] * 3}]}

    def test_case_served_from_the_prefix_cache_is_invalid(self):
        gates = {**DEFAULT_GATES, "min_speedup": 1.0}
        self.assertTrue(compare(self._result(0), gates)["accepted"])
        hit = compare(self._result(60), gates)
        self.assertEqual(hit["reasons"], ["bs1-ctx10k: invalid, prefix cache served 6.0% of prompt "
                                          "tokens beyond the 0-token shared prefix (max_cache_hit_rate)"])
        self.assertEqual(hit["cache_hit_rates"], {"bs1-ctx10k": 0.06})

    def test_shared_template_prefix_within_the_allowance_does_not_invalidate_a_case(self):
        """Every r3 prompt shares a 74-82 token template prefix: 8% of a 1k prompt from the radix cache."""
        def result(cached_per_request, batch=2):
            requests = [{"prompt_tokens": 1000, "cached_tokens": cached_per_request}] * batch
            sample = {"throughput": 100.0, "ttft_p99_ms": 100.0, "tpot_p99_ms": 10.0, "error_rate": None,
                      "fallback_rate": None, "peak_memory_gb": None, "prompt_tokens": 1000 * batch,
                      "cached_tokens": cached_per_request * batch, "requests": requests}
            return {"measurements": [{"case_id": "bs2-ctx1k", "quality_passed": True,
                                      "baseline_samples": [sample] * 3, "candidate_samples": [sample] * 3}]}

        gates = {**DEFAULT_GATES, "min_speedup": 1.0, "allowed_prefix_tokens": 96}
        template = compare(result(82), gates)
        self.assertTrue(template["accepted"], template["reasons"])
        self.assertEqual((template["cache_hit_rates"], template["raw_cache_hit_rates"]),
                         ({"bs2-ctx1k": 0.0}, {"bs2-ctx1k": 0.082}))
        self.assertFalse(compare(result(82), {**gates, "allowed_prefix_tokens": 0})["accepted"])
        beyond = compare(result(160), gates)
        self.assertEqual(beyond["reasons"], ["bs2-ctx1k: invalid, prefix cache served 6.4% of prompt tokens "
                                             "beyond the 96-token shared prefix (max_cache_hit_rate)"])

    def test_unreported_cached_tokens_is_a_listed_gap(self):
        decision = compare(self._result(None), {**DEFAULT_GATES, "min_speedup": 1.0})
        self.assertEqual(decision["gates_not_enforced"]["max_cache_hit_rate"], "cached_tokens not reported")


class SpeedMetricTests(unittest.TestCase):
    def _result(self, baseline, candidate):
        def sample(tps, round_ms, accept_len, tpot_ms=4.0):
            return {"throughput": tps, "ttft_p99_ms": 100.0, "tpot_p99_ms": tpot_ms,
                    "error_rate": None, "fallback_rate": None, "peak_memory_gb": None,
                    "round_ms": round_ms, "accept_len": accept_len}

        return {"measurements": [{"case_id": "bs1-ctx10k", "quality_passed": True,
                                  "baseline_samples": [sample(*baseline)] * 3,
                                  "candidate_samples": [sample(*candidate)] * 3}]}

    def test_round_ms_metric_credits_a_cheaper_round_that_tokens_per_second_hides(self):
        """A faster kernel whose arm drew a lower accept length loses on tokens/s alone."""
        result = self._result(baseline=(250.0, 11.0, 2.75), candidate=(240.0, 10.0, 2.4))
        by_tps = compare(result, {**DEFAULT_GATES, "min_speedup": 1.0})
        by_round = compare(result, {**DEFAULT_GATES, "min_speedup": 1.0, "speed_metric": "round_ms"})
        self.assertFalse(by_tps["accepted"])
        self.assertTrue(by_round["accepted"], by_round["reasons"])
        self.assertAlmostEqual(by_round["speedup"], 1.1)
        self.assertEqual(by_round["case_metrics"]["bs1-ctx10k"]["round_ms"],
                         {"baseline": 11.0, "candidate": 10.0, "ratio": 10.0 / 11.0})

    def test_accept_length_outside_the_band_rejects_even_a_faster_round(self):
        result = self._result(baseline=(250.0, 11.0, 2.75), candidate=(240.0, 10.0, 2.4))
        gates = {**DEFAULT_GATES, "min_speedup": 1.0, "speed_metric": "round_ms",
                 "max_accept_len_shift": 0.1}
        self.assertEqual(compare(result, gates)["reasons"],
                         ["bs1-ctx10k: accept length ratio 0.8727 outside 1 +/- max_accept_len_shift"])
        self.assertTrue(compare(result, {**gates, "max_accept_len_shift": 0.15})["accepted"])

    def test_tpot_metric_is_lower_is_better(self):
        result = self._result(baseline=(100.0, 4.0, 1.0, 10.0), candidate=(100.0, 4.0, 1.0, 8.0))
        decision = compare(result, {**DEFAULT_GATES, "min_speedup": 1.0, "speed_metric": "tpot"})
        self.assertAlmostEqual(decision["speedup"], 1.25)


class TailGateTests(unittest.TestCase):
    """Tail latency: geomean of per-case median-p99 ratios, plus a loose per-case guard."""

    BASE = (100.0, 104.0, 96.0, 102.0, 98.0, 101.0)
    JITTER = (97.0, 104.0, 99.0, 105.0, 96.0, 102.0)
    AA_NOISE = (1.08, 0.92, 1.06, 0.94, 1.08, 0.93, 1.02, 0.98, 1.07, 0.95)

    def _result(self, ttft, tpot):
        def sample(tps, ttft_ms, tpot_ms):
            return {"throughput": tps, "ttft_p99_ms": ttft_ms, "tpot_p99_ms": tpot_ms,
                    "error_rate": 0.0, "fallback_rate": 0.0, "peak_memory_gb": 1.0}

        rows = []
        for i, (ft, fp) in enumerate(zip(ttft, tpot, strict=True)):
            rows.append({
                "case_id": f"case{i}",
                "quality_passed": True,
                "baseline_samples": [sample(1000.0, v, v / 10) for v in self.BASE],
                "candidate_samples": [sample(1020.0, ft * v, fp * v / 10) for v in self.JITTER],
            })
        return {"measurements": rows}

    def _gates(self):
        return {**DEFAULT_GATES, "max_quality_drop": 0.10}

    def test_aa_noise_of_8_percent_per_case_passes(self):
        decision = compare(self._result(self.AA_NOISE, self.AA_NOISE[::-1]), self._gates())
        self.assertTrue(decision["accepted"], decision["reasons"])
        self.assertLess(decision["tail"]["ttft"]["geomean"], 1.01)
        self.assertGreater(decision["tail"]["ttft"]["worst_case"], 1.05)

    def test_uniform_ttft_regression_fails_on_geomean(self):
        decision = compare(self._result([1.06] * 10, [1.0] * 10), self._gates())
        self.assertFalse(decision["accepted"])
        self.assertEqual(
            decision["reasons"],
            ["geomean ttft_p99_ms ratio 1.0600 exceeds 1 + max_ttft_regression"],
        )

    def test_single_case_spike_fails_the_per_case_guard(self):
        ttft = [1.0] * 10
        ttft[3] = 1.20
        decision = compare(self._result(ttft, [1.0] * 10), self._gates())
        self.assertLess(decision["tail"]["ttft"]["geomean"], 1.05)
        self.assertEqual(decision["tail"]["ttft"]["worst_case_id"], "case3")
        self.assertEqual(
            decision["reasons"],
            ["case3: ttft_p99_ms ratio 1.2000 exceeds 1 + max_case_tail_regression"],
        )

    def test_absolute_caps_still_apply_per_sample(self):
        result = self._result([1.0] * 10, [1.0] * 10)
        result["measurements"][0]["candidate_samples"][2]["error_rate"] = 0.01
        decision = compare(result, self._gates())
        self.assertEqual(decision["reasons"], ["case0: error_rate exceeds max_error_rate"])


class AgentPreflightTests(unittest.TestCase):
    def _cfg(self, argv0, stage_commands=None):
        cfg = demo_config()
        cfg["agent"] = {"argv": [argv0, "{prompt}"], "stage_commands": stage_commands or {}}
        return cfg

    def test_real_run_refuses_an_agent_path_from_another_machine(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            with self.assertRaisesRegex(ValueError, r"agent\.argv\[0\] '/nonexistent/host/agent'"):
                Controller(self._cfg("/nonexistent/host/agent"), run)
            self.assertFalse(run.exists())

    def test_bare_name_must_resolve_on_path(self):
        with self.assertRaisesRegex(ValueError, "not on PATH"):
            check_agent_commands(self._cfg("no-such-agent-cli-e2etool"))
        check_agent_commands(self._cfg("sh"))

    def test_non_executable_file_and_stage_commands_are_checked(self):
        with tempfile.NamedTemporaryFile() as plain:
            with self.assertRaisesRegex(ValueError, "not executable"):
                check_agent_commands(self._cfg(plain.name))
            with self.assertRaisesRegex(ValueError, r"stage_commands\.e2e\[0\]"):
                check_agent_commands(self._cfg(sys.executable, {"e2e": [plain.name, "{request}"]}))


class OptimizerRequestFieldTests(unittest.TestCase):
    def test_generic_optimizer_passes_its_configured_python_to_cells(self):
        from e2e_harness.extensions import get_optimizer

        fields = get_optimizer({"kind": "generic", "repo": "/x", "python": "/opt/venv/bin/python"}).request_fields()
        self.assertEqual(fields, {"optimizer_python": "/opt/venv/bin/python"})
        self.assertEqual(get_optimizer({"kind": "generic", "repo": "/x"}).request_fields(), {})


class UnconfirmedStagesTests(unittest.TestCase):
    """optimizer.unconfirmed_stages: the receipt-less branch r2 ran from a hand-edited deployment."""

    def _validate(self, config, stage="block", verdict="unconfirmed: integrate decides", export=None):
        from e2e_harness.evidence import file_hash
        from e2e_harness.extensions import get_optimizer

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "candidate.patch").write_text("diff\n")
            export = export or {"path": "candidate.patch", "sha256": file_hash(base / "candidate.patch")}
            result = {"best": {"verdict": verdict}, "kernel_exports": [export]}
            optimizer = get_optimizer({"kind": "generic", "repo": "/x", **config})
            return optimizer.validate(result, {"stage": stage, "task_contracts": []}, base)

    def test_receiptless_cell_result_is_rejected_unless_its_stage_is_configured(self):
        with self.assertRaisesRegex(ValueError, "list the stage in optimizer.unconfirmed_stages"):
            self._validate({})
        with self.assertRaisesRegex(ValueError, "no evaluations"):
            self._validate({"unconfirmed_stages": ["layer"]}, stage="block")
        self.assertIsNone(self._validate({"unconfirmed_stages": ["block", "layer"]}))

    def test_configured_stage_still_rejects_a_confirmed_looking_verdict(self):
        with self.assertRaisesRegex(ValueError, "neither evaluator receipts nor an unconfirmed verdict"):
            self._validate({"unconfirmed_stages": ["block"]}, verdict="faster 1.08x")

    def test_configured_stage_still_rejects_an_export_at_the_wrong_path(self):
        with self.assertRaisesRegex(ValueError, "missing artifact"):
            self._validate({"unconfirmed_stages": ["block"]},
                           export={"path": "other.patch", "sha256": "0" * 64})

    def test_configured_stage_still_rejects_an_export_whose_sha_changed(self):
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            self._validate({"unconfirmed_stages": ["block"]},
                           export={"path": "candidate.patch", "sha256": "0" * 64})

    def test_unconfirmed_stages_must_name_cell_stages(self):
        from e2e_harness.extensions import get_optimizer

        for bad in (["e2e"], "block"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "unconfirmed_stages"):
                get_optimizer({"kind": "generic", "repo": "/x", "unconfirmed_stages": bad})


class FastAcceptanceTests(unittest.TestCase):
    def test_winner_selected_on_a_non_final_suite_is_marked_pending(self):
        from e2e_harness.config import load_config, read_json, write_json
        from e2e_harness.mock import MockBackend

        class FastE2E(MockBackend):
            def execute(self, req, stop, fds):
                super().execute(req, stop, fds)
                if req["stage"] == "e2e":
                    out = read_json(req["output_path"])
                    write_json(req["output_path"], {**out, "acceptance": {"suite": "fast", "final": False}})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = demo_config()
            cfg["gpu_pool"]["reservation_dir"] = str(root / "locks")
            write_json(root / "in.json", cfg)
            Controller(load_config(root / "in.json"), root / "run", True, FastE2E()).run()
            winners = read_json(root / "run" / "winner.json")["winners"]
            chosen = [w for w in winners.values() if "job" in w]
            self.assertTrue(chosen)
            for winner in chosen:
                self.assertIs(winner["final"], False)
                self.assertIn("final acceptance needs the full suite", winner["pending"])
            self.assertIn("Final acceptance pending", (root / "run" / "report.md").read_text())

    def test_campaign_decision_keeps_the_notes_accept_wrote(self):
        from e2e_harness.config import load_config, read_json, write_json
        from e2e_harness.mock import MockBackend

        class NotedE2E(MockBackend):
            def execute(self, req, stop, fds):
                super().execute(req, stop, fds)
                if req["stage"] == "e2e":
                    out = read_json(req["output_path"])
                    write_json(req["output_path"], {**out, "notes": ["memory sampler failed"]})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = demo_config()
            cfg["gpu_pool"]["reservation_dir"] = str(root / "locks")
            write_json(root / "in.json", cfg)
            Controller(load_config(root / "in.json"), root / "run", True, NotedE2E()).run()
            decisions = read_json(root / "run" / "report.json")["decisions"]
        self.assertTrue(decisions)
        for decision in decisions.values():
            self.assertEqual(decision["notes"], ["memory sampler failed"])


class GatewayRetryTests(unittest.TestCase):
    """r2's capture burned both attempts on a gateway 403 in 10 s and blocked everything after it."""

    REFUSAL = "Failed to authenticate. API Error: 403 request blocked by the gateway's abuse filter"

    def _run(self, refusals, log_line=REFUSAL, retries=6):
        from e2e_harness.config import load_config, write_json
        from e2e_harness.mock import MockBackend

        calls = []

        class Gateway(MockBackend):
            def execute(self, req, stop, fds):
                if req["stage"] == "capture" and req["job_id"].startswith("layout-a"):
                    calls.append(Path(req["output_path"]).parent.name)
                    if len(calls) <= refusals:
                        Path(req["log_path"]).write_text("starting agent\n" + log_line + "\n")
                        raise RuntimeError(f"command exited 1; see {req['log_path']}")
                return super().execute(req, stop, fds)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cfg = demo_config()
        cfg["gpu_pool"]["reservation_dir"] = str(root / "locks")
        cfg["budget"].update(attempts=1, gateway_backoff_seconds=0.01, gateway_retries=retries)
        write_json(root / "in.json", cfg)
        Controller(load_config(root / "in.json"), root / "run", True, Gateway()).run()
        db = sqlite3.connect(root / "run" / "state.sqlite")
        try:
            state, data = db.execute("SELECT state, data FROM jobs WHERE id='layout-a.r0.capture'").fetchone()
        finally:
            db.close()
        failures = [json.loads(f.read_text()) for f in
                    sorted((root / "run" / "jobs" / "layout-a.r0.capture").glob("attempt-1*/failure.json"))]
        return state, json.loads(data), calls, failures

    def test_gateway_refusal_backs_off_without_spending_an_attempt(self):
        state, data, calls, failures = self._run(refusals=2)
        self.assertEqual((state, data["attempts"]), ("passed", 1))
        self.assertEqual(calls, ["attempt-1"] * 3)
        self.assertEqual([f["gateway_error"] for f in failures], [self.REFUSAL] * 2)
        self.assertEqual(sorted(f["retry_after_s"] for f in failures), [0.01, 0.02])

    def test_task_failure_still_spends_the_attempt(self):
        state, data, calls, _ = self._run(refusals=1, log_line="Traceback: KeyError 'evaluations'")
        self.assertEqual((state, calls), ("failed", ["attempt-1"]))

    def test_a_gateway_that_never_recovers_fails_after_the_retry_budget(self):
        state, _, calls, _ = self._run(refusals=99, retries=2)
        self.assertEqual((state, len(calls)), ("failed", 3))


class RunIdentityTests(unittest.TestCase):
    def _config(self, root, **agent):
        import shutil

        from e2e_harness.config import write_json

        cfg = demo_config()
        template = root / "AGENTS.md.in"
        shutil.copyfile(cfg["cell"]["agents_template"], template)
        cfg["cell"]["agents_template"] = str(template)
        cfg["gpu_pool"]["reservation_dir"] = str(root / "locks")
        cfg["agent"].update(agent)
        write_json(root / "in.json", cfg)
        return template

    def test_editing_a_referenced_template_mid_run_refuses_resume_until_extend(self):
        """r2 changed @-referenced cell templates mid-run and the config hash never saw it."""
        from e2e_harness.config import load_config, read_json, referenced_files
        from e2e_harness.mock import MockBackend

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = self._config(root)
            Controller(load_config(root / "in.json"), root / "run", True, MockBackend()).run()
            template.write_text(template.read_text() + "\nuse the other image\n")
            with self.assertRaisesRegex(ValueError, "referenced file"):
                Controller(read_json(root / "run" / "config.json"), root / "run", True, MockBackend()).run()
            out = subprocess.run([sys.executable, str(RUN), "extend", str(root / "run")],
                                 capture_output=True, text=True)
            migration = read_json(root / "run" / "migrations.json")[-1]
            identity = read_json(root / "run" / "identity.json")
            current = referenced_files(read_json(root / "run" / "config.json"))
            changed = [str(template.resolve())]
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(list(migration["files_changed"]), changed)
        self.assertEqual(identity["files_sha256"], current)

    def test_stage_model_reaches_the_agent_command_and_the_result(self):
        """r2's wrapper overrode --model, so request and result named a model that never ran."""
        from e2e_harness.agent import AgentBackend
        from e2e_harness.config import load_config, read_json
        from e2e_harness.mock import MockBackend

        argv, env = [], {}

        class Recording(MockBackend):
            def execute(self, req, stop, fds):
                if req["job_id"] == "layout-a.r0.capture":
                    # The real backend's argv for this request, without starting it.
                    real = AgentBackend()
                    with unittest.mock.patch("e2e_harness.agent.run_process",
                                             lambda a, *rest: (argv.extend(a), env.update(rest[4]))):
                        real.execute(req, stop, fds)
                return super().execute(req, stop, fds)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._config(root, argv=["agent", "--model", "{agent_model}", "{prompt}"],
                         model_by_stage={"default": "model-a", "capture": "model-b"})
            Controller(load_config(root / "in.json"), root / "run", True, Recording()).run()
            jobs = root / "run" / "jobs"
            capture = read_json(jobs / "layout-a.r0.capture" / "attempt-1" / "result.json")
            discover = read_json(jobs / "layout-a.r0.discover" / "attempt-1" / "result.json")
        self.assertEqual(argv[:3], ["agent", "--model", "model-b"])
        self.assertEqual((env["E2ETOOL_AGENT_MODEL"], env["E2ETOOL_JOB_ID"]), ("model-b", "layout-a.r0.capture"))
        self.assertEqual(capture["agent_models"], {"agent": "model-b"})
        self.assertEqual(discover["agent_models"], {"agent": "model-a"})

    def test_model_by_stage_without_a_command_that_takes_it_is_refused(self):
        from e2e_harness.config import load_config

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._config(root, model_by_stage={"default": "model-a"})
            with self.assertRaisesRegex(ValueError, "no agent command takes {agent_model}"):
                load_config(root / "in.json")
            self._config(root, argv=["agent", "--model", "{agent_model}", "{prompt}"])
            with self.assertRaisesRegex(ValueError, "needs a default"):
                load_config(root / "in.json")


class SkillBudgetTests(unittest.TestCase):
    def test_file_and_directory_skills_count_toward_max_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "one.md").write_text("a" * 60)
            (tmp / "tree").mkdir()
            (tmp / "tree" / "SKILL.md").write_text("b" * 60)
            skills = {"cell": [{"id": "one", "path": str(tmp / "one.md")}, {"id": "tree", "path": str(tmp / "tree")}]}
            with self.assertRaisesRegex(ValueError, "exceeds skills.max_bytes"):
                freeze_skills({"skills": {**skills, "max_bytes": 100}}, tmp / "small")
            self.assertFalse((tmp / "small").exists())
            manifest = freeze_skills({"skills": {**skills, "max_bytes": 120}}, tmp / "fits")
            self.assertEqual([e["id"] for e in manifest["entries"]], ["one", "tree"])


class CliRecoveryTests(unittest.TestCase):
    def _demo(self, tmp):
        run = Path(tmp) / "demo"
        subprocess.run([sys.executable, str(RUN), "cpu-demo", "--run-dir", str(run)], check=True, capture_output=True)
        return run

    def test_extend_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._demo(tmp)
            out = subprocess.run(
                [sys.executable, str(RUN), "extend", str(run), "--wall-seconds", "123456"],
                capture_output=True, text=True,
            )
            self.assertEqual(out.returncode, 0, out.stderr)
            cfg = json.loads((run / "config.json").read_text())
            self.assertEqual(cfg["budget"]["wall_seconds"], 123456)
            identity = json.loads((run / "identity.json").read_text())
            self.assertEqual(identity["config_hash"], digest(cfg))
            self.assertTrue((run / "migrations.json").exists())

            out = subprocess.run(
                [sys.executable, str(RUN), "reset", str(run), "--include-passed"],
                capture_output=True, text=True,
            )
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("reset", out.stdout)
            db = sqlite3.connect(run / "state.sqlite")
            try:
                states = {state for (state,) in db.execute("SELECT state FROM jobs")}
            finally:
                db.close()
            self.assertEqual(states, {"pending"})
            self.assertTrue(list((run / "jobs").glob("*.previous-*")))

    def _cli(self, *argv):
        return subprocess.run([sys.executable, str(RUN), *argv], capture_output=True, text=True)

    def _states(self, run):
        db = sqlite3.connect(run / "state.sqlite")
        try:
            return {k: (state, json.loads(data)) for k, state, data in db.execute("SELECT * FROM jobs")}
        finally:
            db.close()

    def _set(self, run, job, state, data=None):
        from e2e_harness.engine import Journal

        journal = Journal(run / "state.sqlite")
        try:
            journal.set(job, state, data if data is not None else self._states(run)[job][1])
        finally:
            journal.close()

    def test_reset_with_dependents_rearms_every_downstream_job_and_nothing_else(self):
        """r2 reset capture and then had to name its nine dependents by hand."""
        with tempfile.TemporaryDirectory() as tmp:
            run = self._demo(tmp)
            out = self._cli("reset", str(run), "layout-a.r1.layer", "--with-dependents")
            states = self._states(run)
            migration = json.loads((run / "migrations.json").read_text())[-1]
        self.assertEqual(out.returncode, 0, out.stderr)
        expected = {"layout-a.r1.layer", "layout-a.r1.route.draft_extend", "layout-a.r1.route.draft_chain",
                    "layout-a.r1.integrate", "layout-a.r1.round", "layout-a.r1.e2e"}
        expected |= {k for k in states if k.startswith("layout-a.r2.")}
        self.assertEqual({k for k, (state, _) in states.items() if state == "pending"}, expected)
        self.assertEqual((migration["action"], set(migration["jobs"]), migration["with_dependents"]),
                         ("reset", expected, True))

    def test_adopt_records_a_validating_attempt_as_the_pass_without_rerunning(self):
        """r2 marked three block rows passed with a script that bypassed the CLI and validation."""
        job = "layout-a.r1.block.attn"
        with tempfile.TemporaryDirectory() as tmp:
            run = self._demo(tmp)
            self._set(run, job, "failed", {"attempts": 2, "error": "late"})
            out = self._cli("adopt", str(run), job, "attempt-2")
            state, row = self._states(run)[job]
            migration = json.loads((run / "migrations.json").read_text())[-1]
            result = run / "jobs" / job / "attempt-2" / "result.json"
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual((state, row["adopted"], row["result_path"]), ("passed", "attempt-2", str(result.resolve())))
        self.assertEqual((migration["action"], migration["job"], migration["attempt"]), ("adopt", job, "attempt-2"))

    def test_adopt_refuses_an_attempt_whose_result_does_not_validate(self):
        job = "layout-a.r1.block.attn"
        with tempfile.TemporaryDirectory() as tmp:
            run = self._demo(tmp)
            self._set(run, job, "failed", {"attempts": 2, "error": "late"})
            result = run / "jobs" / job / "attempt-2" / "result.json"
            result.write_text(json.dumps({**json.loads(result.read_text()), "attempt_id": "other"}))
            out = self._cli("adopt", str(run), job, "attempt-2")
            state = self._states(run)[job][0]
            e2e = self._cli("adopt", str(run), "layout-a.r1.e2e", "attempt-1")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("stale/wrong result: attempt_id", out.stderr)
        self.assertEqual(state, "failed")
        self.assertIn("rerun it instead", e2e.stderr)

    def test_finish_ends_a_running_cell_at_its_next_tick(self):
        """r2 ended three cells by echoing now+30 into each .deadline by hand."""
        job = "layout-a.r1.block.moe"
        with tempfile.TemporaryDirectory() as tmp:
            run = self._demo(tmp)
            idle = self._cli("finish", str(run), job)
            self._set(run, job, "running")
            for n, at in ((1, 10), (2, 2_000_000_000)):
                cell = run / "jobs" / job / f"attempt-{n}" / "cell"
                cell.mkdir(parents=True, exist_ok=True)
                (cell / ".deadline").write_text(str(at))
            before = time.time()
            out = self._cli("finish", str(run), job)
            deadline = float((cell / ".deadline").read_text())
            migration = json.loads((run / "migrations.json").read_text())[-1]
        self.assertIn("is passed, not running", idle.stderr)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertLessEqual(int(before), deadline)
        self.assertLessEqual(deadline, time.time())
        self.assertEqual(migration, {**migration, "action": "finish", "job": job, "attempt": "attempt-2",
                                     "deadline_was": 2_000_000_000})

    def _init(self, tmp, lengths):
        base = Path(tmp)
        (base / "m").mkdir()
        (base / "o").mkdir()
        cell = base / "cell.json"
        cell.write_text(json.dumps({"agents_template": demo_config()["cell"]["agents_template"]}))
        out = base / "campaign.json"
        layouts = [{"name": "tp1", "world_size": 1, "tp": 1, "rank_mapping": "one", "speculation": "none"}]
        proc = subprocess.run(
            [sys.executable, str(RUN), "init", "--optimizer-kind", "hiker",
             "--model-repo", str(base / "m"), "--model-path", str(base / "m"),
             "--optimizer-repo", str(base / "o"), "--bs", "1,8", "--gpus", "0",
             "--parallel", json.dumps(layouts), "--lengths", json.dumps(lengths),
             "--agent-argv", '["agent","{prompt}"]', "--cell", str(cell), "--out", str(out)],
            capture_output=True, text=True,
        )
        return proc, out

    def test_init_writes_a_loadable_config(self):
        lengths = [{"name": "short", "distribution": "uniform", "input_tokens": [1024, 1024], "output_tokens": 256}]
        with tempfile.TemporaryDirectory() as tmp:
            proc, out = self._init(tmp, lengths)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(out.read_text())["lengths"][0]["name"], "short")

    def test_failed_init_leaves_no_config_behind(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, out = self._init(tmp, [])
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("lengths", proc.stderr)
            self.assertFalse(out.exists())

    def test_status_prints_the_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._demo(tmp)
            out = subprocess.run([sys.executable, str(RUN), "status", str(run)], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(json.loads(out.stdout), json.loads((run / "report.json").read_text()))


if __name__ == "__main__":
    unittest.main()


class BenchToolTests(unittest.TestCase):
    """A task may only advertise a bench task the bench tool implements.

    The layer cell's TASK.md said `tools/e2e-r3/bench.py --task layer`; the tool's --task
    choices were the four block names. The cell spent its first half hour on the round's
    clock discovering that and falling back to the serve-level harness on its own.
    """

    BENCH = (
        "sudo docker run --rm --gpus '\"device=0\"' -v /models:/models --entrypoint bash img "
        "-lc \"cd {root} && PYTHONPATH={root}/python python tools/e2e-r3/bench.py "
        "--task {task} --capture /models/rec --weights /models/w --all\""
    )

    def tool(self, root, choices):
        path = root / "tools" / "e2e-r3" / "bench.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "import argparse\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument(\"--task\", required=True,\n"
            f"                choices={choices!r})\n"
        )
        return path

    def test_a_task_the_tool_does_not_implement_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tool(root, ["attn-kda", "attn-mla", "moe", "dense-ffn"])
            problems = bench_problems(self.BENCH.format(root=root, task="layer"))
            self.assertEqual(len(problems), 1)
            self.assertIn("--task layer", problems[0])
            self.assertIn("does not implement", problems[0])
            self.assertIn("attn-kda", problems[0])

    def test_a_task_the_tool_implements_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tool(root, ["attn-kda", "attn-mla", "moe", "dense-ffn"])
            self.assertEqual(bench_problems(self.BENCH.format(root=root, task="moe")), [])

    def test_the_same_missing_task_twice_is_reported_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tool(root, ["moe"])
            command = self.BENCH.format(root=root, task="layer")
            self.assertEqual(len(bench_problems(command + " " + command)), 1)

    def test_an_unresolvable_or_silent_tool_is_not_a_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = self.BENCH.format(root=root, task="layer")
            self.assertEqual(bench_problems(missing), [])
            self.tool(root, ["moe"])
            silent = (root / "tools" / "e2e-r3" / "bench.py")
            silent.write_text("ap.add_argument('--task')\n")
            self.assertEqual(bench_problems(self.BENCH.format(root=root, task="layer")), [])
            self.assertEqual(bench_problems("bash scripts/bench_kernel.sh moe solution/k.py"), [])
