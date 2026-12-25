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
from e2e_harness.evidence import _check_integrate_collective_audit
from e2e_harness.hiker.bench_core import expand_call_chain, scan_solution_anti_cheat
from e2e_harness.mock import MockBackend, demo_config
from e2e_harness.task_contract import _check_collective_fidelity, validate_task_contract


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

    def test_multi_gpu_collective_fidelity_blocks_nccl_downgrade(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # Build a fake passed r0.baseline dependency with custom collectives (no NCCL).
            share_p = td / "share_evidence.json"
            share_p.write_text(
                json.dumps(
                    {
                        "live_collective_kernels": [
                            "k3_ar_all_reduce_low_sm_kernel",
                            "flashinfer_decode_cp_a2a_alltoall",
                        ]
                    }
                )
            )
            base_res_p = td / "baseline_result.json"
            base_res_p.write_text(json.dumps({"share_evidence": _ref(share_p)}))

            # 1. Multi-GPU layer running generic NCCL without live confirmation -> rejected.
            contract, req = self._build_flexible_contract(
                td,
                smoke={
                    "passed": True,
                    "workloads": ["w1", "w2"],
                    "world_size": 8,
                    "top_kernels": [
                        {"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "self_cuda_ms": 0.18, "pct": 24.6}
                    ],
                },
                table={"unit": "ms", "per_workload": {"w1": 0.30, "w2": 0.32}},
            )
            contract["gpus"] = 8
            with self.assertRaisesRegex(ValueError, "without live serving NCCL confirmation"):
                validate_task_contract(contract, "layer", req, td)

            # 2. Contradicts live r0.baseline custom collectives -> rejected even with nccl_expected_in_serving=True.
            contract, req = self._build_flexible_contract(
                td,
                smoke={
                    "passed": True,
                    "workloads": ["w1", "w2"],
                    "world_size": 8,
                    "nccl_expected_in_serving": True,
                    "collective_parity_note": "pretending nccl is used",
                    "top_kernels": [
                        {"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "self_cuda_ms": 0.18, "pct": 24.6}
                    ],
                },
                table={"unit": "ms", "per_workload": {"w1": 0.30, "w2": 0.32}},
            )
            contract["gpus"] = 8
            req["dependencies"] = {
                "tp8.r0.baseline": {"stage": "baseline", "result_path": str(base_res_p)}
            }
            with self.assertRaisesRegex(ValueError, "contradicting live serving custom collective"):
                validate_task_contract(contract, "layer", req, td)

            # 3. Real custom collectives in offline reference -> passes!
            contract, req = self._build_flexible_contract(
                td,
                smoke={
                    "passed": True,
                    "workloads": ["w1", "w2"],
                    "world_size": 8,
                    "top_kernels": [
                        {"name": "all_reduce_push_res_kernel", "self_cuda_ms": 0.03, "pct": 10.0},
                        {"name": "decode_cp_a2a_alltoall_kernel", "self_cuda_ms": 0.02, "pct": 7.0},
                    ],
                },
                table={"unit": "ms", "per_workload": {"w1": 0.24, "w2": 0.25}, "serving_profile_ms": 0.2468},
            )
            contract["gpus"] = 8
            req["dependencies"] = {
                "tp8.r0.baseline": {"stage": "baseline", "result_path": str(base_res_p)}
            }
            validate_task_contract(contract, "layer", req, td)

            # 4. Live baseline genuinely uses NCCL -> offline NCCL passes!
            nccl_share_p = td / "share_nccl.json"
            nccl_share_p.write_text(
                json.dumps({"top_kernels_bs4": [{"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL"}]})
            )
            nccl_res_p = td / "baseline_nccl.json"
            nccl_res_p.write_text(json.dumps({"share_evidence": _ref(nccl_share_p)}))
            contract, req = self._build_flexible_contract(
                td,
                smoke={
                    "passed": True,
                    "workloads": ["w1", "w2"],
                    "world_size": 8,
                    "top_kernels": [
                        {"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "self_cuda_ms": 0.18, "pct": 24.6}
                    ],
                },
                table={"unit": "ms", "per_workload": {"w1": 0.30, "w2": 0.32}},
            )
            contract["gpus"] = 8
            req["dependencies"] = {
                "tp8.r0.baseline": {"stage": "baseline", "result_path": str(nccl_res_p)}
            }
            validate_task_contract(contract, "layer", req, td)

            # 5. Explicit justification without contradicting custom baseline -> passes!
            contract, req = self._build_flexible_contract(
                td,
                smoke={
                    "passed": True,
                    "workloads": ["w1", "w2"],
                    "world_size": 8,
                    "nccl_expected_in_serving": True,
                    "collective_parity_note": "Stock deployment disables custom AR and runs NCCL RING_LL.",
                    "top_kernels": [
                        {"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "self_cuda_ms": 0.18, "pct": 24.6}
                    ],
                },
                table={"unit": "ms", "per_workload": {"w1": 0.30, "w2": 0.32}},
            )
            contract["gpus"] = 8
            validate_task_contract(contract, "layer", req, td)

            # 6. Strict non-simulated multi-GPU task with empty top_kernels -> rejected.
            with self.assertRaisesRegex(ValueError, "requires non-empty smoke.top_kernels"):
                _check_collective_fidelity(
                    {"passed": True, "workloads": ["w1", "w2"], "top_kernels": []},
                    {"task_id": "E2E/layer", "gpus": 8},
                    "layer",
                    {"simulate": False, "capabilities": {}},
                    {"require_multi_gpu_smoke_kernels": True, "require_collective_parity": True},
                    flexible=False,
                )

    def test_integrate_collective_audit_rejects_nccl_downgrade(self):
        # Clean audit passes
        _check_integrate_collective_audit(
            {
                "collective_audit": {"passed": True, "downgraded_to_generic_nccl": False},
                "routes": [{"name": "layer", "collective_audit": {"passed": True, "downgraded_to_generic_nccl": False}}],
            }
        )
        # Downgraded to generic NCCL -> rejected
        with self.assertRaisesRegex(ValueError, "downgraded_to_generic_nccl=true"):
            _check_integrate_collective_audit(
                {
                    "routes": [
                        {"name": "layer", "collective_audit": {"passed": True, "downgraded_to_generic_nccl": True}}
                    ]
                }
            )
        # Failed collective audit -> rejected
        with self.assertRaisesRegex(ValueError, "collective_audit.passed is false"):
            _check_integrate_collective_audit(
                {"collective_audit": {"passed": False, "reason": "attn AR fell back to dist.all_reduce"}}
            )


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
