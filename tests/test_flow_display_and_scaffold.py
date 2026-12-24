from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness import accept, cli, config, perf_pool, quality
from e2e_harness.config import load_config, read_json
from e2e_harness.display import render_flow_text, render_plan_text, render_report_markdown
from e2e_harness.engine import build_plan
from e2e_harness.scaffold import scaffold_experiment
from e2e_harness.startup import check_agent_commands, check_cell_templates


class ScaffoldAndExternalConfigTests(unittest.TestCase):
    def test_scaffold_refuses_destination_inside_repository(self):
        with self.assertRaisesRegex(ValueError, "outside the harness repository"):
            scaffold_experiment(ROOT / "tmp-illegal-experiment")

    def test_scaffold_staged_creates_valid_external_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "my-exp"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["scaffold", str(dest), "--workflow", "staged"])
            self.assertEqual(rc, 0)
            for rel in (
                "campaign.json",
                "accept-site.json",
                "judge.json",
                "docs/DEVICE.md",
                "docs/ADDITIONAL.md",
                "hiker/run.yaml.in",
                "hiker/secrets.env",
                "scripts/run_agent.sh",
                "scripts/run_judge.sh",
                "CONFIG_CHECKLIST.md",
            ):
                self.assertTrue((dest / rel).is_file(), f"missing {rel}")

            cfg = load_config(dest / "campaign.json")
            self.assertEqual(cfg["workflow"], "staged")
            self.assertEqual(cfg["optimizer"]["kind"], "hiker")
            self.assertTrue(cfg["optimizer"]["managed_devices"])
            self.assertEqual(cfg["optimizer"]["registration_paths"], ["ops/"])
            self.assertEqual(cfg["cell"]["driver"]["result"]["kind"], "hiker_ledger")
            self.assertEqual(cfg["cell"]["device_doc"], str((dest / "docs" / "DEVICE.md").resolve()))
            self.assertIn("default", cfg["cell"]["additional_doc"])
            dev_text = (dest / "docs" / "DEVICE.md").read_text()
            self.assertIn("## Profiling", dev_text)
            self.assertIn("hiker gpu-run", dev_text)
            self.assertIn("ncu", dev_text)
            self.assertIn("run-iket", dev_text)
            self.assertIn("hiker-e2e", [s["id"] for s in cfg["skills"]["cell"]])
            self.assertEqual((dest / "hiker" / "secrets.env").stat().st_mode & 0o777, 0o600)
            self.assertFalse(cfg["budget"]["serving_opt_enabled"])
            self.assertGreaterEqual(len(cfg["lengths"]), 5)
            check_agent_commands(cfg)
            self.assertEqual(check_cell_templates(cfg), [])
            self.assertIn("e2e", cfg["agent"].get("stage_commands", {}))

            # Explicit --optimizer-kind generic remains supported without hiker/ templates or cell.driver.
            dest_generic = Path(tmp) / "my-exp-generic"
            buf_g = io.StringIO()
            with redirect_stdout(buf_g):
                rc_g = cli.main(["scaffold", str(dest_generic), "--workflow", "staged", "--optimizer-kind", "generic"])
            self.assertEqual(rc_g, 0)
            cfg_g = load_config(dest_generic / "campaign.json")
            self.assertEqual(cfg_g["optimizer"]["kind"], "generic")
            self.assertIsNone(cfg_g["cell"].get("driver"))
            self.assertFalse((dest_generic / "hiker").exists())

            # Static example campaign also defaults to hiker.
            ex_cfg = read_json(ROOT / "examples" / "campaign.example.json")
            self.assertEqual(ex_cfg["optimizer"]["kind"], "hiker")
            self.assertTrue(ex_cfg["optimizer"]["managed_devices"])

            # Scaffolded accept-site.json has a 15/15 matrix aligned with campaign.json, arm_args, and judge.json.
            site = accept.load_site(dest / "accept-site.json")
            self.assertEqual(len(site.matrix), 15)
            req = {"matrix": config.matrix(cfg, cfg["parallel"][0])}
            matched = accept.request_entries(site, req)
            self.assertEqual(len(matched), 15)
            a_cmd = site.server.render(site.server.start_argv, "/repo/a", "srv-a", "A")
            b_cmd = site.server.render(site.server.start_argv, "/repo/b", "srv-b", "B")
            self.assertIn("MYMODEL_FUSED=0", a_cmd)
            self.assertNotIn("MYMODEL_NEW_OP=1", a_cmd)
            self.assertIn("MYMODEL_FUSED=1", b_cmd)
            self.assertIn("MYMODEL_NEW_OP=1", b_cmd)
            jcfg = quality.load_judge_config(site.quality.judge)
            self.assertTrue(Path(jcfg.argv[0]).is_file())

            plan_text = render_plan_text(cfg, build_plan(cfg))
            self.assertIn("EVOINF-EVOINFER PLAN", plan_text)
            self.assertIn("serving_opt=OFF", plan_text)
            self.assertIn("r0.discover -> r0.baseline -> r0.capture", plan_text)

    def test_perf_pool_cli_build_passes_lint_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            dest = td / "exp"
            scaffold_experiment(dest, workflow="staged")
            corpus = td / "corpus.txt"
            corpus.write_text(" ".join(f"word{i}" for i in range(600)) + "\n")
            site = accept.load_site(dest / "accept-site.json")
            subset = [e for e in site.matrix if e.batch <= 8]
            need = perf_pool.per_session_need(subset, warmup_waves=1, waves=1)
            argv = ["build", "--corpus", str(corpus), "--out-dir", str(dest / "perf")]
            for bname, cnt in sorted(need.items()):
                argv += ["--bucket", f"{bname}=30:80:{cnt}"]
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = perf_pool.main(argv)
            self.assertEqual(rc, 0)
            pool = perf_pool.load_pool(dest / "perf" / "pool.jsonl", dest / "perf" / "pool.lock.json")
            self.assertEqual(perf_pool.lint_pool(pool, subset, 1, 1, []), [])

    def test_scaffold_autonomous_creates_valid_external_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "my-auto-exp"
            info = scaffold_experiment(dest, workflow="autonomous")
            self.assertEqual(info["workflow"], "autonomous")
            cfg = load_config(dest / "campaign.json")
            self.assertEqual(cfg["workflow"], "autonomous")
            self.assertEqual(cfg["gates"]["contract_mode"], "flexible")
            plan = build_plan(cfg)
            self.assertIn("tp4.r0.baseline", [j["id"] for j in plan])
            self.assertIn("tp4.r1.optimize", [j["id"] for j in plan])


class FlowDisplayAndWatchTests(unittest.TestCase):
    def test_cpu_demo_progress_watch_pretty_status_and_mermaid_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "demo-run"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["cpu-demo", "--run-dir", str(run_dir)])
            self.assertEqual(rc, 0)

            # Enriched report.md contains Mermaid flowchart and Stage Progress table.
            report_md = (run_dir / "report.md").read_text()
            self.assertIn("```mermaid", report_md)
            self.assertIn("flowchart LR", report_md)
            self.assertIn("## Stage Progress", report_md)
            self.assertIn("## Selected candidates", report_md)

            # Default `status` stays backward-compatible raw JSON.
            st_json = io.StringIO()
            with redirect_stdout(st_json):
                self.assertEqual(cli.main(["status", str(run_dir)]), 0)
            self.assertEqual(json.loads(st_json.getvalue()), read_json(run_dir / "report.json"))

            # `status --pretty`, `progress`, and `watch --once` render the visual flow.
            for argv in (
                ["status", str(run_dir), "--pretty"],
                ["progress", str(run_dir)],
                ["watch", str(run_dir), "--once"],
            ):
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(cli.main(argv), 0)
                text = out.getvalue()
                self.assertIn("EVOINF-EVOINFER FLOW", text)
                self.assertIn("Progress :", text)
                self.assertIn("Flow  :", text)
                self.assertIn("Selected Winners:", text)

            # `progress --format markdown` works as well.
            md_out = io.StringIO()
            with redirect_stdout(md_out):
                self.assertEqual(cli.main(["progress", str(run_dir), "--format", "markdown"]), 0)
            self.assertIn("```mermaid", md_out.getvalue())

    def test_quickstart_mock_hiker_script_runs_real_controller_end_to_end(self):
        import subprocess

        script = ROOT / "examples" / "quickstart-mock-hiker" / "run_example.sh"
        with tempfile.TemporaryDirectory() as tmp:
            ext_dir = Path(tmp) / "qs-ext"
            proc = subprocess.run(
                ["bash", str(script), str(ext_dir)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            run_dir = ext_dir / "runs" / "demo-run"
            rep = read_json(run_dir / "report.json")
            self.assertEqual(rep["status"], "complete")
            self.assertFalse(rep["simulated"])
            self.assertAlmostEqual(rep["winners"]["tp4"]["speedup"], 1.19, places=2)
            self.assertEqual(rep["jobs"]["tp4.r1.block.ffn"]["state"], "skipped")
            self.assertEqual(rep["jobs"]["tp4.r1.layer"]["state"], "passed")
            report_md = (run_dir / "report.md").read_text()
            self.assertIn("```mermaid", report_md)
            self.assertIn("r1.e2e [PASS]", report_md)

    def test_builtin_hiker_adapter_and_bundle_and_arm_args_validation(self):
        from e2e_harness import accept
        from e2e_harness.cell_campaign import result_collectors
        from e2e_harness.extensions import get_optimizer
        from e2e_harness.hiker import bundle as hiker_bundle
        from e2e_harness.scaffold import build_aligned_accept_matrix

        opt = get_optimizer({"kind": "hiker", "repo": str(ROOT), "platforms": ["nvidia"]})
        self.assertEqual(opt.name, "hiker")
        self.assertTrue(opt.managed_gpus)
        self.assertIn("hiker_ledger", result_collectors({"kind": "hiker", "repo": str(ROOT)}))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            task_py = td / "dummy_task.py"
            task_py.write_text("NAME = 'dummy'\nGPUS = 4\n")
            bundled = hiker_bundle.render(task_py)
            self.assertIn("e2e_bench_core", bundled)
            self.assertIn("_worker-rank", bundled)
            self.assertIn("GPUS = 4", bundled)

            # per_dp_rank 15/15 matrix alignment helper scales global batch by dp.
            lengths = [
                {"name": "uniform_short", "distribution": "uniform_short"},
                {"name": "uniform_mid_short", "distribution": "uniform_mid_short"},
                {"name": "one_long_rest_short", "distribution": "1_long_rest_short"},
                {"name": "two_long_rest_short", "distribution": "2_long_rest_short"},
                {"name": "mixed_bimodal", "distribution": "bimodal"},
            ]
            mat = build_aligned_accept_matrix([1, 8, 32], lengths, dp=4, batch_scope="per_dp_rank")
            self.assertEqual(len(mat), 15)
            by_id = {m["id"]: m for m in mat}
            self.assertEqual(by_id["bs1-one_long_rest_short"]["batch"], 4)
            self.assertEqual(sum(by_id["bs32-mixed_bimodal"]["composition"].values()), 128)

            # server.arm_args requires '{arm_args}' placeholder in start_argv.
            bad_site = td / "bad-site.json"
            bad_site.write_text(
                json.dumps(
                    {
                        "name": "bad-site",
                        "server": {
                            "start_argv": ["echo", "{repo}"],
                            "arm_args": {"A": ["-e", "X=0"], "B": ["-e", "X=1"]},
                            "port": 30000,
                        },
                        "api": {"base_url": "http://127.0.0.1:{port}", "served_model": "m"},
                        "perf": {"max_tokens": 16, "pool": "p.jsonl", "pool_lock": "p.lock"},
                        "matrix": [{"id": "bs1-short", "batch": 1, "bucket": "short"}],
                        "quality": {"cases": "c.jsonl", "lock": "c.lock", "judge": "j.json"},
                        "suites": {"fast": {"matrix": ["bs1-short"], "quality_per_bucket": 1}, "full": {"matrix": "all", "quality_per_bucket": "all"}},
                    }
                )
            )
            with self.assertRaisesRegex(accept.SiteError, "arm_args"):
                accept.load_site(bad_site)


if __name__ == "__main__":
    unittest.main()
