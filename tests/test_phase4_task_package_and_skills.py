"""Phase 4 tests: lightweight bench_assets wiring (on-demand weights, no weight copying),
refined DEVICE.md / round.md profiling commands & discipline, capture prompt contract,
and EN/ZH skill + configuration documentation parity."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness.agent import prompt_for
from e2e_harness.cell_campaign import Campaign
from e2e_harness.config import load_config, write_json
from e2e_harness.engine import Controller
from e2e_harness.hiker import cell as hiker_cell
from e2e_harness.mock import MockBackend, demo_config
from e2e_harness.scaffold import DEFAULT_ADDITIONAL_DOC, GENERIC_DEVICE_DOC, HIKER_DEVICE_DOC, scaffold_experiment


def _make_fake_hiker_repo(root: Path, *, task: str = "E2E/test_op") -> Path:
    (root / "src" / "hiker" / "bench" / "adapters" / "sol_execbench").mkdir(parents=True, exist_ok=True)
    (root / "src" / "hiker" / "gpu_runner").mkdir(parents=True, exist_ok=True)
    (root / "src" / "hiker" / "infra").mkdir(parents=True, exist_ok=True)
    (root / "infra").mkdir(parents=True, exist_ok=True)
    (root / "infra" / "claude-settings.json").write_text('{"env": {}}\n', encoding="utf-8")
    (root / "src" / "hiker" / "bench" / "adapters" / "sol_execbench" / "custom_op.py").write_text(
        "def required_gpus(problem_dir):\n    return 1\n", encoding="utf-8"
    )
    (root / "src" / "hiker" / "gpu_runner" / "runner.py").write_text(
        "HIKER_EXTRA_RO_MOUNTS = 'x'\n", encoding="utf-8"
    )
    (root / "src" / "hiker" / "infra" / "container.py").write_text(
        "HIKER_CONTAINER_USER = '1000:1000'\n", encoding="utf-8"
    )
    kw = root / "skills" / "KernelWiki"
    kw.mkdir(parents=True, exist_ok=True)
    (kw / "SKILL.md").write_text("# KernelWiki\nBlackwell notes.\n", encoding="utf-8")

    op_dir = root / "ops" / task
    op_dir.mkdir(parents=True, exist_ok=True)
    (op_dir / "workload.jsonl").write_text('{"uuid": "w1", "axes": {"T": 1}}\n', encoding="utf-8")
    (op_dir / "timings.csv").write_text("uuid,baseline_ms\nw1,1.25\n", encoding="utf-8")
    return root


class LightweightBenchAssetsTests(unittest.TestCase):
    def test_controller_creates_lightweight_bench_assets_without_weights_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg_in = demo_config()
            cfg_in["parallel"] = cfg_in["parallel"][:1]
            cfg_in["budget"]["rounds"] = 1
            cfg_in["gpu_pool"] = {"ids": [0, 1, 2, 3], "reservation_dir": str(td / "locks")}
            cfg_path = td / "campaign.json"
            write_json(cfg_path, cfg_in)

            run_dir = td / "run"
            report = Controller(load_config(cfg_path), run_dir, True, MockBackend()).run()
            self.assertEqual(report["status"], "complete")

            assets_dir = run_dir / "bench_assets"
            self.assertTrue(assets_dir.is_dir())
            for sub in ("capture", "baselines", "references", "docs"):
                self.assertTrue((assets_dir / sub).is_dir(), f"missing bench_assets/{sub}")
            self.assertFalse((assets_dir / "weights").exists(), "bench_assets must not duplicate model weights")

            cap_attempt = max((run_dir / "jobs" / "layout-a.r0.capture").glob("attempt-*"))
            capture_req = json.loads((cap_attempt / "request.json").read_text(encoding="utf-8"))
            self.assertEqual(capture_req["bench_assets_dir"], str(assets_dir.resolve()))

            capture_prompt = prompt_for(capture_req)
            self.assertIn("bench_assets_dir", capture_prompt)
            self.assertIn("never copy checkpoint weights", capture_prompt)
            self.assertIn("--quick", capture_prompt)
            self.assertIn("NaN", capture_prompt)

    def test_campaign_values_exposes_bench_assets_and_scaffold_wires_cli_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            out_dir = td / "exp"
            scaffold_experiment(out_dir, workflow="staged", optimizer_kind="hiker")
            cfg = load_config(out_dir / "campaign.json")
            launch = cfg["cell"]["driver"]["launch"]
            self.assertIn("--bench-assets", launch)
            idx = launch.index("--bench-assets")
            self.assertEqual(launch[idx + 1], "{bench_assets}")

            run_dir = td / "run"
            assets_dir = run_dir / "bench_assets"
            assets_dir.mkdir(parents=True)
            attempt = run_dir / "jobs" / "tp4.r1.block.moe" / "attempt-1"
            attempt.mkdir(parents=True)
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
                "bench_assets_dir": str(assets_dir),
                "gpus": [0],
                "task_contracts": [{"task_id": "E2E/test_op", "benchmarks_sha": "a" * 64, "workload_ids": ["w1"]}],
                "seeds": [],
                "skills": {"entries": []},
                "config": cfg,
            }
            camp = Campaign(req, threading.Event(), tick_s=0.1)
            vals = camp.values(3600)
            self.assertEqual(vals["bench_assets"], str(assets_dir.resolve()))

    def test_hiker_cell_dry_run_records_bench_assets_and_injects_round_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            hiker_repo = _make_fake_hiker_repo(td / "hiker", task="E2E/test_op")
            assets_dir = td / "bench_assets"
            (assets_dir / "capture").mkdir(parents=True)
            cell_dir = td / "cell"
            (cell_dir / "hiker-run" / "e2e").mkdir(parents=True)
            (cell_dir / "hiker-run" / "e2e" / "TASK.md").write_text("# E2E/test_op\n", encoding="utf-8")
            (cell_dir / "hiker-run" / "e2e" / "DEVICE.md").write_text(HIKER_DEVICE_DOC, encoding="utf-8")
            (cell_dir / "hiker-run" / "e2e" / "ADDITIONAL.md").write_text(DEFAULT_ADDITIONAL_DOC, encoding="utf-8")

            run_yaml = td / "run.template.yaml"
            run_yaml.write_text(
                "task: {task}\nbudget_seconds: {budget}\ngpus: {gpus_list}\n",
                encoding="utf-8",
            )

            rc = hiker_cell.main(
                [
                    "--cell",
                    str(cell_dir),
                    "--hiker",
                    str(hiker_repo),
                    "--task",
                    "E2E/test_op",
                    "--gpus",
                    "0",
                    "--seconds",
                    "1800",
                    "--run-yaml",
                    str(run_yaml),
                    "--bench-assets",
                    str(assets_dir),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)

            meta = json.loads((cell_dir / "hiker-run" / "e2e-cell.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["bench_assets"], str(assets_dir.resolve()))
            self.assertTrue(meta["timings_csv_complete"])
            self.assertTrue(meta["seed_eval_disabled"])

            round_md = (cell_dir / "hiker-run" / "flow" / "prompts" / "round.md").read_text(encoding="utf-8")
            self.assertIn(str(assets_dir.resolve()), round_md)
            self.assertIn("do NOT block with `--wait`", round_md)
            self.assertIn("idea / change / measurement / verdict / lesson", round_md)
            self.assertIn("run `ncu`/`run-iket`/`nsys` separately", round_md)


class DeviceDocAndSkillsParityTests(unittest.TestCase):
    def test_hiker_device_doc_has_exact_profiling_commands_and_exit_codes(self):
        for expected in (
            "ncu --set full --kernel-name regex:<your_kernel>",
            "--launch-skip 10 --launch-count 1",
            "run-iket --output-dir \"$PWD/../state/profiles/iket_run_001\"",
            "profile --postprocess perfetto --",
            "nsys profile -o \"$PWD/../state/profiles/nsys_run_001\"",
            "--trace cuda,nvtx,osrt --cuda-graph-trace node",
            "`selftest`: `0` = all evaluated workloads passed; `3`",
            "`submit`: `0` = quick pre-check passed & queued; `4`",
            "`6` = quick pre-check failed",
            "`126` (output path outside `<task_dir>`)",
            "`127` (docker start failed or stray `--` before command)",
            "never block with `--wait`",
            "Never copy weights",
            "idea / hypothesis",
            "lesson:",
        ):
            self.assertIn(expected, HIKER_DEVICE_DOC, f"missing from HIKER_DEVICE_DOC: {expected}")

        self.assertIn("never copy weights", GENERIC_DEVICE_DOC.lower())
        self.assertIn("Implementation Mode", DEFAULT_ADDITIONAL_DOC)

    def test_kernel_task_tuning_en_and_zh_skills_in_sync(self):
        en = (ROOT / "skills" / "kernel-task-tuning" / "SKILL.md").read_text(encoding="utf-8")
        zh = (ROOT / "skills" / "kernel-task-tuning" / "SKILL.zh.md").read_text(encoding="utf-8")

        for token in (
            "TASK.md",
            "DEVICE.md",
            "ADDITIONAL.md",
            "render-additional",
            "timings.csv",
            "--quick",
            "--profile-smoke",
            "serving_profile_ms",
            "bench_assets",
            "safe_open",
            "NaN",
            "require_layer_seed_inheritance",
        ):
            self.assertIn(token, en, f"missing '{token}' in skills/kernel-task-tuning/SKILL.md")
            self.assertIn(token, zh, f"missing '{token}' in skills/kernel-task-tuning/SKILL.zh.md")

        # Stale mandatory inherited_seeds.json default must not remain in either language.
        self.assertNotIn("require_layer_seed_inheritance = true", en)
        self.assertNotIn("require_layer_seed_inheritance = true", zh)
        self.assertIn("Never copy checkpoint weights", en)
        self.assertIn("严禁将权重拷贝进任务目录", zh)

    def test_hiker_e2e_zh_and_configuration_docs_synced(self):
        hiker_zh = (ROOT / "skills" / "hiker-e2e" / "SKILL.zh.md").read_text(encoding="utf-8")
        for token in ("timings.csv", "--quick", "--profile-smoke", "chain_repeats"):
            self.assertIn(token, hiker_zh, f"missing '{token}' in skills/hiker-e2e/SKILL.zh.md")

        cfg_en = (ROOT / "docs" / "CONFIGURATION.md").read_text(encoding="utf-8")
        cfg_zh = (ROOT / "docs" / "CONFIGURATION.zh.md").read_text(encoding="utf-8")
        for token in (
            "cell.device_doc",
            "cell.additional_doc",
            "additional_override.md",
            "required_device_sections",
            "fast_crash_s",
            "max_fast_crashes",
            "max_candidate_exports",
            "{bench_assets}",
            "baseline_parity_bounds",
            "forbidden_reference_kernels",
            "min_block_e2e_gain",
            "block_fast_track_e2e",
            "block_fast_track_min_e2e_speedup",
        ):
            self.assertIn(token, cfg_en, f"missing '{token}' in docs/CONFIGURATION.md")
            self.assertIn(token, cfg_zh, f"missing '{token}' in docs/CONFIGURATION.zh.md")


if __name__ == "__main__":
    unittest.main()
