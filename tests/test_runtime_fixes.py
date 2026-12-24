"""Regression tests for runtime fixes discovered during end-to-end Kimi-K3 TP8+DCP8+EP8 campaign:
1. `clone_snapshot` & `hydrate_hiker_skill_submodules` preserve EvoKernel git-submodule skills.
2. `e2e`/`e2e_full` exit code 2 with a schema-valid rejected `result.json` is recorded as a
   completed REJECTED verdict instead of crashing and retrying 5 times.
3. `round` explicit `correctness_passed: false` fails fast without burning 5 retries on the same
   frozen commit and triggers bounded upstream `integrate` rework with root-cause feedback.
4. `patches/hiker/0001-multi-gpu-and-eval-env.patch` auto-mounts run-level `<run_dir>/bench_assets`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness.config import load_config, write_json
from e2e_harness.engine import Controller, clone_snapshot
from e2e_harness.hiker import cell as hiker_cell
from e2e_harness.mock import MockBackend, demo_config


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


class SubmoduleHydrationTests(unittest.TestCase):
    def test_clone_snapshot_and_cell_hydrator_preserve_populated_skill_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # Create a real git submodule repo and embed it under skills/KernelWiki
            sub_repo = td / "sub_kernelwiki"
            sub_repo.mkdir()
            _git(sub_repo, "init", "-q")
            (sub_repo / "SKILL.md").write_text("# KernelWiki\nSM103 guide.\n", encoding="utf-8")
            _git(sub_repo, "add", "-A")
            _git(sub_repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init sub")

            main_repo = td / "evokernel"
            main_repo.mkdir()
            _git(main_repo, "init", "-q")
            (main_repo / "README.md").write_text("evokernel\n", encoding="utf-8")
            _git(main_repo, "add", "-A")
            _git(main_repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init main")
            subprocess.run(
                [
                    "git",
                    "-c",
                    "protocol.file.allow=always",
                    "-C",
                    str(main_repo),
                    "submodule",
                    "add",
                    "-q",
                    str(sub_repo),
                    "skills/KernelWiki",
                ],
                check=True,
            )
            _git(main_repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "add skill submodule")

            # 1) clone_snapshot should preserve populated skills/KernelWiki/SKILL.md
            snap = td / "snap"
            clone_snapshot(main_repo, snap)
            self.assertTrue((snap / "skills" / "KernelWiki" / "SKILL.md").is_file())
            self.assertIn("SM103 guide", (snap / "skills" / "KernelWiki" / "SKILL.md").read_text(encoding="utf-8"))

            # 2) Plain git clone leaves skills/KernelWiki empty; hydrate_hiker_skill_submodules restores it
            raw_clone = td / "raw_clone"
            subprocess.run(["git", "clone", "--quiet", str(main_repo), str(raw_clone)], check=True)
            self.assertFalse((raw_clone / "skills" / "KernelWiki" / "SKILL.md").exists())
            hydrated = hiker_cell.hydrate_hiker_skill_submodules(raw_clone)
            self.assertEqual(hydrated, ["KernelWiki"])
            self.assertTrue((raw_clone / "skills" / "KernelWiki" / "SKILL.md").is_file())


class RejectedE2EExitCode2Tests(unittest.TestCase):
    def test_e2e_exit_code_2_with_valid_rejected_result_completes_without_retrying(self):
        class RejectingAcceptBackend(MockBackend):
            def __init__(self):
                super().__init__()
                self.e2e_calls = 0

            def execute(self, request, stop, fds):
                super().execute(request, stop, fds)
                if request["stage"] == "e2e":
                    self.e2e_calls += 1
                    res = json.loads(Path(request["output_path"]).read_text(encoding="utf-8"))
                    # Make candidate fail quality gate so compare() marks accepted=False
                    for m in res["measurements"]:
                        m["quality_passed"] = False
                    res["decision"] = {
                        "accepted": False,
                        "speedup": 1.15,
                        "reasons": ["quality verdict failed"],
                        "quality": {"passed": False, "r_aa": 0.9, "r_ab": 0.7},
                    }
                    write_json(request["output_path"], res)
                    raise RuntimeError(f"command exited 2; see {request['log_path']}")

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg_in = demo_config()
            cfg_in["parallel"] = cfg_in["parallel"][:1]
            cfg_in["budget"]["rounds"] = 1
            cfg_in["budget"]["attempts"] = 5
            cfg_in["gpu_pool"] = {"ids": [0, 1, 2, 3], "reservation_dir": str(td / "locks")}
            cfg_path = td / "campaign.json"
            write_json(cfg_path, cfg_in)

            backend = RejectingAcceptBackend()
            run_dir = td / "run"
            report = Controller(load_config(cfg_path), run_dir, True, backend).run()

            self.assertEqual(backend.e2e_calls, 1, "rejected e2e must not retry 5 times on same commit")
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["jobs"]["layout-a.r1.e2e"]["state"], "passed")
            dec = report["decisions"]["layout-a.r1.e2e"]
            self.assertFalse(dec["accepted"])
            self.assertEqual(dec["quality"]["r_aa"], 0.9)
            self.assertEqual(report["winners"]["layout-a"]["selection"], "baseline")


class RoundCorrectnessAutoReworkTests(unittest.TestCase):
    def test_round_correctness_failure_fails_fast_and_auto_reworks_integrate_once(self):
        class RoundCatchesBugOnceBackend(MockBackend):
            def __init__(self):
                super().__init__()
                self.integrate_requests = []
                self.round_calls = 0

            def execute(self, request, stop, fds):
                stage = request["stage"]
                if stage == "integrate":
                    self.integrate_requests.append(request)
                super().execute(request, stop, fds)
                if stage == "round":
                    self.round_calls += 1
                    if self.round_calls == 1:
                        res = json.loads(Path(request["output_path"]).read_text(encoding="utf-8"))
                        res["status"] = "failed"
                        res["correctness_passed"] = False
                        res["root_cause"] = {
                            "location": "mem/cake_inplace.py::CakePrefillRunner",
                            "summary": "shared ws_master clobbers w1_alpha",
                        }
                        write_json(request["output_path"], res)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg_in = demo_config()
            cfg_in["parallel"] = cfg_in["parallel"][:1]
            cfg_in["budget"]["rounds"] = 1
            cfg_in["budget"]["attempts"] = 5
            cfg_in["budget"]["max_integrate_reworks"] = 1
            cfg_in["gpu_pool"] = {"ids": [0, 1, 2, 3], "reservation_dir": str(td / "locks")}
            cfg_path = td / "campaign.json"
            write_json(cfg_path, cfg_in)

            backend = RoundCatchesBugOnceBackend()
            run_dir = td / "run"
            report = Controller(load_config(cfg_path), run_dir, True, backend).run()

            # First round failed fast on attempt 1 (did NOT retry round 5 times!),
            # automatically triggered 1 rework of integrate with root-cause feedback,
            # and second round + e2e succeeded cleanly.
            self.assertEqual(backend.round_calls, 2)
            self.assertEqual(len(backend.integrate_requests), 2)
            rework_fb = str(backend.integrate_requests[1].get("feedback") or "")
            self.assertIn("CakePrefillRunner", rework_fb)
            self.assertIn("ARCHIVED PRIOR WORKSPACE", rework_fb)
            self.assertEqual(report["status"], "complete")
            self.assertTrue(report["decisions"]["layout-a.r1.e2e"]["accepted"])

    def test_round_auto_rework_is_bounded_by_max_integrate_reworks(self):
        class AlwaysBrokenRoundBackend(MockBackend):
            def __init__(self):
                super().__init__()
                self.integrate_calls = 0
                self.round_calls = 0

            def execute(self, request, stop, fds):
                stage = request["stage"]
                if stage == "integrate":
                    self.integrate_calls += 1
                super().execute(request, stop, fds)
                if stage == "round":
                    self.round_calls += 1
                    res = json.loads(Path(request["output_path"]).read_text(encoding="utf-8"))
                    res["status"] = "failed"
                    res["correctness_passed"] = False
                    write_json(request["output_path"], res)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg_in = demo_config()
            cfg_in["parallel"] = cfg_in["parallel"][:1]
            cfg_in["budget"]["rounds"] = 1
            cfg_in["budget"]["attempts"] = 5
            cfg_in["budget"]["max_integrate_reworks"] = 1
            cfg_in["gpu_pool"] = {"ids": [0, 1, 2, 3], "reservation_dir": str(td / "locks")}
            cfg_path = td / "campaign.json"
            write_json(cfg_path, cfg_in)

            backend = AlwaysBrokenRoundBackend()
            run_dir = td / "run"
            report = Controller(load_config(cfg_path), run_dir, True, backend).run()

            self.assertEqual(backend.integrate_calls, 2)
            self.assertEqual(backend.round_calls, 2)
            self.assertEqual(report["jobs"]["layout-a.r1.round"]["state"], "failed")
            self.assertEqual(report["jobs"]["layout-a.r1.e2e"]["state"], "blocked")


class HikerPatchBenchAssetsTests(unittest.TestCase):
    def test_patch_0001_includes_run_bench_assets_auto_discovery(self):
        patch_text = (ROOT / "patches" / "hiker" / "0001-multi-gpu-and-eval-env.patch").read_text(encoding="utf-8")
        self.assertIn("def _discover_run_bench_assets", patch_text)
        self.assertIn('cand = parent / "bench_assets"', patch_text)


class WithinPromptSetCvAndAcceptStabilityTests(unittest.TestCase):
    @staticmethod
    def _wave(tps, req_ids, ttft=250.0, tpot=6.0):
        return {
            "throughput": tps,
            "ttft_p99_ms": ttft,
            "tpot_p99_ms": tpot,
            "error_rate": 0.0,
            "fallback_rate": 0.0,
            "peak_memory_gb": 100.0,
            "requests": [{"id": rid, "cached_tokens": 0} for rid in req_ids],
            "prompt_tokens": 1000,
            "cached_tokens": 0,
        }

    def test_within_prompt_set_cv_ignores_inter_prompt_heterogeneity_but_catches_real_instability(self):
        from e2e_harness import config as cfg_mod
        from e2e_harness import evidence

        # Two distinct bs=1 prompts repeated across A1/A2 and B1/B2.
        # On candidate B, prompt p0 is ~151 tok/s and prompt p1 is ~179 tok/s:
        # pooled raw CV is 0.0874 (> 0.05), while within-prompt repetition CV is 0.0195 (<= 0.05).
        stable_res = {
            "measurements": [
                {
                    "case_id": "bs1-one_long_rest_short",
                    "quality_passed": True,
                    "baseline_samples": [
                        self._wave(147.3, ["p0"]),
                        self._wave(150.2, ["p1"]),
                        self._wave(151.9, ["p0"]),
                        self._wave(154.5, ["p1"]),
                    ],
                    "candidate_samples": [
                        self._wave(148.0, ["p0"]),
                        self._wave(175.8, ["p1"]),
                        self._wave(153.9, ["p0"]),
                        self._wave(182.4, ["p1"]),
                    ],
                }
            ]
        }
        dec = evidence.compare(stable_res, {**cfg_mod.DEFAULT_GATES, "adaptive_cv_factor": 1.5})
        self.assertTrue(dec["accepted"], dec["reasons"])
        stab = dec["case_stability"]["bs1-one_long_rest_short"]
        self.assertEqual(stab["scope"], "within_prompt_set")
        self.assertLess(stab["candidate_cv"], 0.025)
        self.assertGreater(stab["raw_candidate_cv"], 0.08)

        # Genuine instability on the SAME prompt p0 (148.0 vs 182.4 -> CV > 0.10) MUST still be rejected.
        unstable_res = {
            "measurements": [
                {
                    "case_id": "bs1-one_long_rest_short",
                    "quality_passed": True,
                    "baseline_samples": [
                        self._wave(147.3, ["p0"]),
                        self._wave(150.2, ["p1"]),
                        self._wave(151.9, ["p0"]),
                        self._wave(154.5, ["p1"]),
                    ],
                    "candidate_samples": [
                        self._wave(148.0, ["p0"]),
                        self._wave(175.8, ["p1"]),
                        self._wave(182.4, ["p0"]),
                        self._wave(176.2, ["p1"]),
                    ],
                }
            ]
        }
        bad = evidence.compare(unstable_res, {**cfg_mod.DEFAULT_GATES, "adaptive_cv_factor": 1.5})
        self.assertFalse(bad["accepted"])
        self.assertTrue(any("unstable candidate repetitions CV=" in r for r in bad["reasons"]))

    def test_quality_judge_short_circuits_identical_both_empty_pairs_only(self):
        from e2e_harness import quality as q

        pairs = [
            q.Pair("p-both-empty", "AB", "c1", "A1", "B1", {
                "pair_id": "p-both-empty", "prompt": "q", "expected": {},
                "response_1": "", "response_2": "   ",
            }),
            q.Pair("p-one-empty", "AB", "c2", "A1", "B1", {
                "pair_id": "p-one-empty", "prompt": "q", "expected": {},
                "response_1": "ANSWER: A", "response_2": "",
            }),
        ]
        seen_ids = []
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp, "judge.py")
            script.write_text(
                "import json, sys\n"
                "prompt = sys.argv[-1]\n"
                "items = json.loads(prompt.split('Items:\\n\\n', 1)[1])\n"
                "out = [{'pair_id': it['pair_id'], 'verdict': 'different', 'reason': 'one empty'} for it in items]\n"
                "print(json.dumps(out))\n",
                encoding="utf-8",
            )
            cfg = q.JudgeConfig(
                argv=(sys.executable, str(script), "--model", "fake-1", "{prompt}"),
                model="fake-1",
                batch_size=8,
                parallelism=1,
            )
            verdicts, raw = q.run_judge(pairs, cfg)
            seen_ids = [pid for r in raw for pid in r["pair_ids"]]
        self.assertEqual(verdicts["p-both-empty"]["verdict"], "same")
        self.assertEqual(verdicts["p-one-empty"]["verdict"], "different")
        self.assertEqual(seen_ids, ["p-one-empty"])

    def test_accept_fire_synchronizes_concurrent_wave_with_barrier(self):
        from unittest import mock
        from e2e_harness import accept

        barriers = []

        def fake_stream(site, messages, max_tokens, extra, *, start_barrier=None):
            barriers.append(start_barrier)
            if start_barrier is not None:
                start_barrier.wait(timeout=5)
            return {"ok": messages[0]["content"]}

        reqs = [([{"role": "user", "content": f"r{i}"}], 16, {}) for i in range(4)]
        with mock.patch.object(accept, "stream_chat", side_effect=fake_stream):
            out = accept.fire(None, reqs, 4)
        self.assertEqual(len(out), 4)
        self.assertTrue(all(b is not None and b is barriers[0] for b in barriers))


if __name__ == "__main__":
    unittest.main()
