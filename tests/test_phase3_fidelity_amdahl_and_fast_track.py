"""Phase 3 tests: anti-silent-fallback capture gates (baseline latency parity & top-kernel audit),
configurable interleaved chain repeats, static AST single-stream anti-cheat scan, Amdahl expected
E2E speedup calculation, and strong-block fast-track E2E locking in winners even when layer fails."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness.blocks import amdahl_expected_e2e_speedup
from e2e_harness.config import load_config, write_json
from e2e_harness.engine import Controller, build_plan
from e2e_harness.hiker.bench_core import expand_call_chain, scan_solution_anti_cheat
from e2e_harness.mock import MockBackend, demo_config
from e2e_harness.task_contract import validate_task_contract


def _ref(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class CaptureFidelityGateTests(unittest.TestCase):
    def _build_flexible_contract(self, td: Path, *, smoke: dict, table: dict) -> tuple[dict, dict]:
        smoke_p = td / "smoke.json"
        smoke_p.write_text(json.dumps(smoke))
        table_p = td / "baseline_table.json"
        table_p.write_text(json.dumps(table))
        contract = {
            "task_id": "E2E/moe",
            "workload_ids": ["w1", "w2"],
            "recipe_evidence": {
                "smoke": _ref(smoke_p),
                "baseline_table": _ref(table_p),
            },
        }
        req = {
            "config": {
                "gates": {
                    "contract_mode": "flexible",
                    "baseline_parity_bounds": [0.5, 2.0],
                    "forbidden_reference_kernels": [r"triton.*bf16_fallback"],
                }
            },
            "capabilities": {},
        }
        return contract, req

    def test_forbidden_and_required_reference_kernels_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 1. Forbidden fallback kernel in smoke.top_kernels -> rejected
            contract, req = self._build_flexible_contract(
                td,
                smoke={
                    "passed": True,
                    "workloads": ["w1", "w2"],
                    "top_kernels": [{"name": "triton_moe_bf16_fallback_kernel", "self_cuda_ms": 0.45, "pct": 92.0}],
                },
                table={"unit": "ms", "per_workload": {"w1": 0.46, "w2": 0.48}},
            )
            with self.assertRaisesRegex(ValueError, "forbidden fallback pattern"):
                validate_task_contract(contract, "block:moe", req, td)

            # 2. Missing required production kernel -> rejected
            contract, req = self._build_flexible_contract(
                td,
                smoke={
                    "passed": True,
                    "workloads": ["w1", "w2"],
                    "required_kernels": [r"trtllm_fp4|flashinfer"],
                    "top_kernels": [{"name": "generic_torch_mm", "self_cuda_ms": 0.25, "pct": 80.0}],
                },
                table={"unit": "ms", "per_workload": {"w1": 0.25, "w2": 0.26}},
            )
            with self.assertRaisesRegex(ValueError, "matched none of required_kernels"):
                validate_task_contract(contract, "block:moe", req, td)

            # 3. Real production kernel passes
            contract, req = self._build_flexible_contract(
                td,
                smoke={
                    "passed": True,
                    "workloads": ["w1", "w2"],
                    "required_kernels": [r"trtllm_fp4|flashinfer"],
                    "top_kernels": [{"name": "flashinfer_trtllm_fp4_moe_kernel", "self_cuda_ms": 0.22, "pct": 85.0}],
                },
                table={"unit": "ms", "per_workload": {"w1": 0.22, "w2": 0.24}, "serving_profile_ms": 0.23},
            )
            validate_task_contract(contract, "block:moe", req, td)

    def test_baseline_latency_parity_catches_slow_fallback_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # Offline baseline is 0.48ms vs serving_profile_ms 0.20ms -> ratio 2.4x > 2.0x -> rejected!
            contract, req = self._build_flexible_contract(
                td,
                smoke={"passed": True, "workloads": ["w1", "w2"]},
                table={"unit": "ms", "per_workload": {"w1": 0.46, "w2": 0.48}, "serving_profile_ms": 0.20},
            )
            with self.assertRaisesRegex(ValueError, "diverges from serving_profile_ms"):
                validate_task_contract(contract, "block:moe", req, td)

            # Unit conversion (us -> ms): 220 us = 0.22 ms vs 0.20 ms -> ratio 1.1x -> passes!
            contract, req = self._build_flexible_contract(
                td,
                smoke={"passed": True, "workloads": ["w1", "w2"]},
                table={"unit": "us", "per_workload": {"w1": 210.0, "w2": 220.0}, "serving_profile_ms": 0.20},
            )
            validate_task_contract(contract, "block:moe", req, td)


class BenchCoreFidelityAndAntiCheatTests(unittest.TestCase):
    def test_expand_call_chain_repeats_interleaved_layers(self):
        calls = [("L0",), ("L1",), ("L2",)]
        self.assertEqual(expand_call_chain(calls, 1), calls)
        self.assertEqual(expand_call_chain(calls, 3), calls * 3)
        self.assertEqual(len(expand_call_chain(calls, 3)), 9)

    def test_static_anti_cheat_scanner_blocks_extra_streams_and_allows_clean_kernels(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            clean_py = td / "clean_kernel.py"
            clean_py.write_text(
                "import torch\n"
                "_CACHE = {}\n"
                "def run(x):\n"
                "    s = torch.cuda.current_stream()\n"
                "    return x + 1\n"
            )
            self.assertEqual(scan_solution_anti_cheat([clean_py]), [])

            bad_stream = td / "bad_stream.py"
            bad_stream.write_text(
                "import torch\n"
                "def run(x):\n"
                "    side = torch.cuda.Stream()\n"
                "    torch.cuda.current_stream().wait_stream(side)\n"
                "    return x\n"
            )
            v = scan_solution_anti_cheat([bad_stream])
            self.assertTrue(any("Stream" in msg for msg in v), v)
            self.assertTrue(any("wait_stream" in msg for msg in v), v)
            # Explicit opt-in allow_multi_stream=True permits streams.
            self.assertEqual(scan_solution_anti_cheat([bad_stream], allow_multi_stream=True), [])

            bad_c_api = td / "bad_capi.py"
            bad_c_api.write_text("SRC = 'cudaStreamCreate(&s);'\n")
            v2 = scan_solution_anti_cheat([bad_c_api])
            self.assertTrue(any("cudaStreamCreate" in msg for msg in v2), v2)


class _LayerFailingMockBackend(MockBackend):
    """Mock backend where block.moe wins big (1.50x), e2e.blocks succeeds, and layer fails."""

    def execute(self, req, stop, fds):
        if req["stage"] == "layer":
            out = {k: req[k] for k in ("run_id", "job_id", "attempt_id", "config_id")}
            out.update(status="failed", simulated=True, reason="simulated multi-GPU layer failure")
            write_json(req["output_path"], out)
            return
        super().execute(req, stop, fds)
        if req["stage"] == "block" and req.get("block_id") == "moe":
            p = Path(req["output_path"])
            if p.is_file():
                data = json.loads(p.read_text())
                if isinstance(data.get("best"), dict):
                    data["best"]["all_geomean"] = 1.50
                    write_json(p, data)


class AmdahlAndBlockFastTrackTests(unittest.TestCase):
    def test_amdahl_expected_e2e_speedup_math(self):
        # moe share=0.60 at 1.34x, attn share=0.30 at 1.10x:
        # saved = 0.60*(1 - 1/1.34) + 0.30*(1 - 1/1.10) = 0.152239 + 0.027273 = 0.179512
        # expected = 1 / (1 - 0.179512) = 1.218786
        res = amdahl_expected_e2e_speedup(
            {"moe": 0.60, "attn": 0.30, "ffn": 0.02},
            {"moe": 1.34, "attn": 1.10},
        )
        self.assertAlmostEqual(res["expected_e2e_speedup"], 1.218786, places=4)
        self.assertEqual(res["dominant_bottleneck"], "moe")
        self.assertIn("moe", res["per_block"])

    def test_block_fast_track_locks_in_winner_even_when_layer_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg_in = demo_config()
            cfg_in["parallel"] = cfg_in["parallel"][:1]
            cfg_in["parallel"][0]["routes"] = []
            cfg_in["budget"].update(
                rounds=1,
                attempts=2,
                block_fast_track_e2e=True,
                block_fast_track_min_e2e_speedup=1.05,
            )
            cfg_in.setdefault("gates", {})["min_block_e2e_gain"] = 1.05
            cfg_in["gpu_pool"] = {"ids": [0, 1, 2, 3], "reservation_dir": str(td / "locks")}
            cfg_path = td / "campaign.json"
            write_json(cfg_path, cfg_in)

            run_dir = td / "run"
            report = Controller(load_config(cfg_path), run_dir, True, _LayerFailingMockBackend()).run()

            # Block fast-track branch ran and was accepted.
            self.assertIn("layout-a.r1.integrate.blocks", report["jobs"])
            self.assertIn("layout-a.r1.round.blocks", report["jobs"])
            self.assertIn("layout-a.r1.e2e.blocks", report["jobs"])
            self.assertEqual(report["jobs"]["layout-a.r1.e2e.blocks"]["state"], "passed")
            self.assertEqual(report["jobs"]["layout-a.r1.layer"]["state"], "failed")

            # Winner was locked in by the fast-track block E2E (NOT rolled back to baseline)!
            winner = report["winners"]["layout-a"]
            self.assertNotEqual(winner.get("selection"), "baseline")
            self.assertEqual(winner["job"], "layout-a.r1.e2e.blocks")
            self.assertEqual(winner["commit_job"], "layout-a.r1.integrate.blocks")
            self.assertEqual(winner["track"], "block_fast_track")
            self.assertGreaterEqual(winner["speedup"], 1.15)

            # Amdahl report is recorded cleanly.
            self.assertIn("layout-a.r1", report["block_amdahl"])
            self.assertGreater(report["block_amdahl"]["layout-a.r1"]["expected_e2e_speedup"], 1.15)
            self.assertFalse(report["block_amdahl"]["layout-a.r1"]["below_min_block_e2e_gain"])


if __name__ == "__main__":
    unittest.main()
