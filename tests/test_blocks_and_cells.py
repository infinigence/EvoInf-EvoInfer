"""Operator blocks, task contracts and the cell campaign runner (CPU only)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sqlite3
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness.agent import uses_cell_driver  # noqa: E402
from e2e_harness.blocks import select_blocks, validate_block_plan, validate_block_shares  # noqa: E402
from e2e_harness.config import load_config, read_json, write_json  # noqa: E402
from e2e_harness.engine import Controller, admit  # noqa: E402
from e2e_harness.evidence import validate_result  # noqa: E402
from e2e_harness.cell_campaign import Campaign, Watch, decide, render  # noqa: E402
from e2e_harness.mock import MockBackend, demo_config  # noqa: E402
from e2e_harness.task_contract import SEEDS_DIR  # noqa: E402

DRIVER_CFG = {"fast_rounds": 5}


def block(bid, gpus=1, supported=True, **extra):
    return {
        "id": bid,
        "operations": [f"model.py:{bid}"],
        "engine_binding": {"symbol": f"{bid}.forward", "call": "rows -> rows"},
        "supported": supported,
        "reason": f"{bid} source",
        "source_refs": [f"model.py:{bid}"],
        "gpus": gpus,
        "task_ids": [f"t-{bid}"],
        **extra,
    }


def plan_request(max_blocks=8):
    return {"config": {"decomposition": {"max_blocks": max_blocks}}, "parallel": {"world_size": 8}}


class BlockPlanTests(unittest.TestCase):
    def test_kernel_level_fragments_are_refused(self):
        plan = {"schema_version": 1, "blocks": [block(f"r{i}") for i in range(18)]}
        with self.assertRaisesRegex(ValueError, "module-level blocks"):
            validate_block_plan(plan, plan_request())

    def test_wide_block_needs_a_reason(self):
        plan = {"schema_version": 1, "blocks": [block("moe", gpus=8)]}
        with self.assertRaisesRegex(ValueError, "gpus_reason"):
            validate_block_plan(plan, plan_request())
        plan["blocks"][0]["gpus_reason"] = "EP dispatch is inside the expert kernel"
        validate_block_plan(plan, plan_request())

    def test_block_needs_engine_entry_and_one_task(self):
        bad = block("moe")
        bad.pop("engine_binding")
        with self.assertRaisesRegex(ValueError, "engine_binding"):
            validate_block_plan({"schema_version": 1, "blocks": [bad]}, plan_request())
        per_case = block("moe", task_ids=[f"t-moe-bs{b}" for b in (1, 4, 8)])
        with self.assertRaisesRegex(ValueError, "exactly one task"):
            validate_block_plan({"schema_version": 1, "blocks": [per_case]}, plan_request())

    def test_selection_by_share(self):
        blocks = [block("attn"), block("moe"), block("ffn"), block("vision", supported=False)]
        caps = select_blocks(blocks, {"attn": 0.30, "moe": 0.55, "ffn": 0.02}, 0.05, 4)
        self.assertTrue(caps["block:attn"]["supported"])
        self.assertTrue(caps["block:moe"]["supported"])
        self.assertIn("tuned inside the layer", caps["block:ffn"]["reason"])
        self.assertEqual(caps["block:vision"]["reason"], "vision source")
        top1 = select_blocks(blocks, {"attn": 0.30, "moe": 0.55, "ffn": 0.02}, 0.05, 1)
        self.assertIn("outside the top 1", top1["block:attn"]["reason"])

    def test_share_validation(self):
        plan = {"blocks": [block("a"), block("b"), block("na", supported=False)]}
        validate_block_shares({"a": 0.3, "b": 0.6}, plan)
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_block_shares({"a": 0.3}, plan)
        with self.assertRaisesRegex(ValueError, "exceed 100%"):
            validate_block_shares({"a": 0.7, "b": 0.7}, plan)


def demo_cfg(tmp, **budget):
    cfg = demo_config()
    cfg["parallel"] = cfg["parallel"][:1]
    cfg["budget"].update(rounds=1, **budget)
    cfg["gpu_pool"] = {"ids": list(range(8)), "reservation_dir": str(Path(tmp) / "locks")}
    return cfg


class ConfigTests(unittest.TestCase):
    def test_wall_budget_must_hold_operator_then_layer(self):
        # The v4/v5 campaigns gave a 14 h operator cell a 12 h wall and a 1.5 h stage.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = demo_cfg(tmp, wall_seconds=43200)
            cfg["cell"]["driver"].update(hours={"block": 14, "layer": 12}, setup_seconds=3600)
            write_json(Path(tmp) / "c.json", cfg)
            with self.assertRaisesRegex(ValueError, "cannot hold 1 round"):
                load_config(Path(tmp) / "c.json")
            cfg["budget"]["wall_seconds"] = 110000
            write_json(Path(tmp) / "c.json", cfg)
            loaded = load_config(Path(tmp) / "c.json")
            self.assertEqual(loaded["budget"]["stage_seconds_by_stage"]["block"], 14 * 3600 + 3600)

    def test_result_kinds_come_from_the_optimizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = demo_cfg(tmp)
            cfg["cell"]["driver"]["result"] = {"kind": "hiker_ledger"}
            write_json(Path(tmp) / "c.json", cfg)
            self.assertEqual(load_config(Path(tmp) / "c.json")["cell"]["driver"]["result"]["kind"], "hiker_ledger")
            cfg["optimizer"] = {"kind": "generic", "repo": ".", "platforms": ["nvidia"]}
            write_json(Path(tmp) / "c.json", cfg)
            with self.assertRaisesRegex(ValueError, "result.kind must be one of command$"):
                load_config(Path(tmp) / "c.json")

    def test_driver_config_is_checked(self):
        for change, message in (
            (lambda d: d.pop("launch"), "launch must be the argv"),
            (lambda d: d.update(result={"kind": "magic"}), "result.kind"),
            (lambda d: d["hours"].pop("layer"), "needs block and layer"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                cfg = demo_cfg(tmp)
                change(cfg["cell"]["driver"])
                write_json(Path(tmp) / "c.json", cfg)
                with self.assertRaisesRegex(ValueError, message):
                    load_config(Path(tmp) / "c.json")

    def test_experiment_facts_have_no_defaults(self):
        for drop, message in (
            (lambda c: c.pop("agent"), "agent.argv is required"),
            (lambda c: c["cell"].pop("agents_template"), "agents_template is required"),
            (lambda c: c["cell"]["driver"].pop("hours"), "hours"),
            (lambda c: c.pop("lengths"), "lengths is required"),
            (lambda c: c["optimizer"].pop("kind"), "optimizer.kind is required"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                cfg = demo_cfg(tmp)
                drop(cfg)
                write_json(Path(tmp) / "c.json", cfg)
                with self.assertRaisesRegex(ValueError, message):
                    load_config(Path(tmp) / "c.json")
        with tempfile.TemporaryDirectory() as tmp:
            write_json(Path(tmp) / "c.json", demo_cfg(tmp))
            self.assertEqual(load_config(Path(tmp) / "c.json")["gpu_pool"]["lock_dirs"], [])

    def test_routes_are_declared_per_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = demo_cfg(tmp)
            cfg["parallel"][0]["routes"] = [{"id": "draft", "after": ["nope"], "instructions": "x"}]
            write_json(Path(tmp) / "c.json", cfg)
            with self.assertRaisesRegex(ValueError, "after must name layer"):
                load_config(Path(tmp) / "c.json")

    def test_driver_owns_cell_stages_for_any_optimizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_json(Path(tmp) / "c.json", demo_cfg(tmp))
            cfg = load_config(Path(tmp) / "c.json")
            for stage, expected in (("block", True), ("layer", True), ("route", True), ("capture", False)):
                self.assertIs(uses_cell_driver({"stage": stage, "config": cfg}), expected)
            cfg["optimizer"]["kind"] = "generic"
            self.assertTrue(uses_cell_driver({"stage": "block", "config": cfg}))
            cfg["cell"].pop("driver")
            self.assertFalse(uses_cell_driver({"stage": "block", "config": cfg}))


class SlowBlocks(MockBackend):
    def execute(self, req, stop, fds):
        if req["stage"] == "block":
            time.sleep(0.6)
        return super().execute(req, stop, fds)


def run_demo(tmp):
    cfg = demo_cfg(tmp)
    write_json(Path(tmp) / "input.json", cfg)
    run = Path(tmp) / "run"
    report = Controller(load_config(Path(tmp) / "input.json"), run, True, SlowBlocks()).run()
    db = sqlite3.connect(run / "state.sqlite")
    spans = {}
    for ts, job, state in db.execute("select ts, job, state from events order by seq"):
        if job.startswith("layout-a.r1.") and state != "pending":
            spans.setdefault(job.split(".", 2)[2], []).append(ts)
    return report, run, {k: (t[0], t[-1]) for k, t in spans.items()}


class ControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.report, cls.run_dir, cls.spans = run_demo(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_operator_blocks_overlap_and_layer_follows(self):
        self.assertEqual(self.report["status"], "complete")
        attn, moe, layer = self.spans["block.attn"], self.spans["block.moe"], self.spans["layer"]
        self.assertLess(max(attn[0], moe[0]), min(attn[1], moe[1]), "1-card blocks run side by side")
        self.assertGreaterEqual(layer[0], max(attn[1], moe[1]))

    def test_only_declared_routes_become_jobs(self):
        self.assertIn("route.draft_extend", self.spans)
        self.assertGreaterEqual(self.spans["route.draft_extend"][0], self.spans["layer"][1])
        self.assertGreaterEqual(self.spans["route.draft_chain"][0], self.spans["route.draft_extend"][1])
        self.assertNotIn("route.draft_b", self.spans, "layout-b's route stays in layout-b")

    def test_small_block_is_left_to_the_layer(self):
        db = sqlite3.connect(self.run_dir / "state.sqlite")
        state, data = db.execute("select state, data from jobs where id='layout-a.r1.block.ffn'").fetchone()
        self.assertEqual(state, "skipped")
        self.assertIn("tuned inside the layer", json.loads(data)["reason"])

    def test_layer_starts_from_the_block_bests(self):
        folder = max((self.run_dir / "jobs" / "layout-a.r1.layer").glob("attempt-*"))
        seeds = read_json(folder / "request.json")["seeds"]
        self.assertEqual({s["source"] for s in seeds}, {"layout-a.r1.block.attn", "layout-a.r1.block.moe"})
        for seed in seeds:
            self.assertTrue(seed["kernel_exports"])

    def capture(self):
        folder = max((self.run_dir / "jobs" / "layout-a.r0.capture").glob("attempt-*"))
        return folder, read_json(folder / "request.json"), read_json(folder / "result.json")

    def test_capture_contract_checks(self):
        folder, request, result = self.capture()
        validate_result(result, request, folder)

        def broken(mutate, message):
            bad = json.loads(json.dumps(result))
            mutate(bad, folder)
            with self.assertRaisesRegex(ValueError, message):
                validate_result(bad, request, folder)

        def rewrite(bad, key, role_or_field, change):
            contract = bad["task_contracts"][key][0]
            item = contract["recipe_evidence"][role_or_field] if role_or_field in contract.get(
                "recipe_evidence", {}
            ) else contract[role_or_field]
            path = Path(item["path"]).with_name("mut-" + Path(item["path"]).name)
            path.write_text(change(Path(item["path"]).read_text()))
            item.update(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

        broken(lambda b, f: b["task_contracts"]["block:moe"][0]["recipe_evidence"].pop("smoke"), "smoke")
        broken(
            lambda b, f: rewrite(
                b, "block:moe", "noise",
                lambda t: t.replace('"keep_threshold": 0.005', '"keep_threshold": 0.001'),
            ),
            "inside the measured p90 noise",
        )
        broken(
            lambda b, f: rewrite(b, "block:moe", "task_md", lambda t: t.replace("`bs4-mixed`", "")),
            "does not list workload bs4-mixed",
        )
        broken(
            lambda b, f: rewrite(b, "block:moe", "task_md", lambda t: t.replace("MoE.forward", "x")),
            "engine entry MoE.forward",
        )
        broken(
            lambda b, f: rewrite(b, "layer", "task_md", lambda t: t.replace(SEEDS_DIR, "x")),
            "operator seeds",
        )
        broken(
            lambda b, f: rewrite(
                b, "block:moe", "agents_md",
                lambda t: t + "\nModel other-site-model with high reasoning is fixed.\n",
            ),
            "not the campaign template",
        )
        broken(
            lambda b, f: b["task_contracts"]["block:moe"].append(b["task_contracts"]["block:moe"][0]),
            "one frozen task per block",
        )


def tar_bytes(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


FAKE_CELL = r'''
import hashlib, json, os, re, sys
from pathlib import Path
if sys.argv[1] == "collect":
    out_path = Path(sys.argv[2])
    root = Path(sys.argv[3])
    ledger = root / ".judge" / "rows.json"
    if not ledger.exists():
        out_path.write_text(json.dumps({"kernel_exports": []}))
        sys.exit(0)
    passing = [r for r in json.loads(ledger.read_text()) if r["passed"]]
    if not passing:
        out_path.write_text(json.dumps({"kernel_exports": []}))
        sys.exit(0)
    best = max(passing, key=lambda r: r["all_geomean"])
    out_path.write_text(json.dumps({
        "evaluations": [{"task_id": best["task_id"], "submission_id": best["submission_id"], "receipt": best["receipt"]}],
        "kernel_exports": [best["export"]],
        "best": {"submission_id": best["submission_id"], "all_geomean": best["all_geomean"]},
    }))
    sys.exit(0)
root = Path.cwd()
ws = (root / "workspace.yaml").read_text()
task = json.loads(re.search(r"tasks:\n  - (.*)", ws).group(1))
flow = json.loads(re.search(r"flows:\n  - (.*)", ws).group(1))
cell = root / task / flow / "0"
mode = os.environ.get("FAKE_CELL_MODE", "ok")
if sys.argv[1] == "prepare":
    (cell / "repo").mkdir(parents=True)
    (cell / "TASK.md").write_text(open(os.environ["FAKE_TASK_MD"]).read())
    agents = "# AGENTS\n" + ("Model other-site-model with high reasoning is fixed.\n" if mode == "foreign" else "")
    (cell / "AGENTS.md").write_text(agents)
    sys.exit(0)
runs = root / "runs.count"
n = int(runs.read_text()) + 1 if runs.exists() else 1
runs.write_text(str(n))
assert "timeout:" in ws
if n == 1:
    sys.exit(137)  # the container was stopped from outside
judge = root / ".judge"
judge.mkdir(parents=True, exist_ok=True)
rows = []
for sid, geo, ok in (("s-slow", 1.05, True), ("s-best", 1.21, True), ("s-bad", 1.90, False)):
    sub = judge / "submissions" / sid
    sub.mkdir(parents=True, exist_ok=True)
    kernel = sub / "kernel.py"
    kernel.write_text(f"# {sid}\n")
    exp = {"path": str(kernel.resolve()), "sha256": hashlib.sha256(kernel.read_bytes()).hexdigest()}
    receipt = sub / "receipt.json"
    receipt.write_text(json.dumps({
        "schema_version": 1, "source": "authoritative", "task_id": task, "submission_id": sid,
        "benchmarks_sha": os.environ["FAKE_BENCH_SHA"], "precision_sha": "p" * 64,
        "workload_results": [{"workload_id": w, "passed": ok, "baseline_ms": 10.0, "kernel_ms": round(10.0 / geo, 4)} for w in os.environ["FAKE_WORKLOADS"].split(",")],
        "exports": [exp],
    }))
    rec = {"path": str(receipt.resolve()), "sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()}
    rows.append({"task_id": task, "submission_id": sid, "passed": ok, "all_geomean": geo, "export": exp, "receipt": rec})
(judge / "rows.json").write_text(json.dumps(rows))
(cell / ".runs").mkdir(exist_ok=True)
(cell / ".runs" / "done").write_text("")
'''

TASK_MD = "".join(
    f"## {h}\n\nx\n\n"
    for h in ("Objective", "Scoring", "Start here", "Candidate contract", "Rules", "Correctness",
              "Workloads", "Back into the engine")
)


FAKE_FLOW = r"""
import json, os, sys
from pathlib import Path
n = int(Path("launches").read_text()) + 1 if Path("launches").exists() else 1
Path("launches").write_text(str(n))
assert Path("TASK.md").exists() and Path("AGENTS.md").exists(), "task docs delivered"
run = Path("results") / f"run{n}"
run.mkdir(parents=True)
Path("solution").mkdir(exist_ok=True)
Path("solution/patch.diff").write_text(f"candidate {n}\n")
(run / "verdict.json").write_text(json.dumps({"speedup": 1.0 + n / 100, "passed": True}))
"""

COLLECT = r"""
import hashlib, json, sys
from pathlib import Path
best = max(Path("results").glob("run*/verdict.json"), key=lambda p: json.loads(p.read_text())["speedup"])
patch = Path("solution/patch.diff").resolve()
ref = {"path": str(patch), "sha256": hashlib.sha256(patch.read_bytes()).hexdigest()}
Path(sys.argv[1]).write_text(json.dumps({
    "evaluations": [{"task_id": "k-moe", "receipt": ref}],
    "kernel_exports": [ref],
    "best": {"submission_id": best.parent.name, "all_geomean": json.loads(best.read_text())["speedup"]},
}))
"""


def base_request(tmp, driver, seeds=()):
    attempt = Path(tmp) / "attempt"
    attempt.mkdir()
    contract = {
        "task_id": "k-moe",
        "flow": "flow/base",
        "benchmarks_sha": "b" * 64,
        "workload_ids": ["w1", "w2"],
    }
    return {
        "run_id": "r", "job_id": "j", "attempt_id": "a", "config_id": "c",
        "stage": "block",
        "output_path": str(attempt / "result.json"),
        "optimizer_workspace": str(tmp),
        "optimizer_python": sys.executable,
        "task_contracts": [contract],
        "seeds": list(seeds),
        "skills": {"entries": []},
        "config": {
            "optimizer": {"kind": "hiker", "repo": str(tmp)},
            "gpu_pool": {"lock_dirs": [str(Path(tmp) / "locks")]},
            "cell": {
                "preflight": {"task_sections": ["Objective", "Engine"], "forbidden_patterns": ["other-site-model"]},
                "driver": {
                    "hours": {"block": 0.0008, "layer": 0.0008},
                    "setup_seconds": 60, "min_free_gb": 0, "fast_rounds": 5,
                    "fast_window_s": 1800, "probe_every_s": 900,
                    **driver,
                },
            },
        },
    }, contract


class CampaignTests(unittest.TestCase):
    def cell_request(self, tmp, mode="ok", seeds=()):
        tmp = Path(tmp)
        fake = tmp / "fake_cell.py"
        fake.write_text(FAKE_CELL)
        (tmp / "TASK.md").write_text(TASK_MD)
        cell = "{task}/{contract.flow}/0"
        request, contract = base_request(tmp, {
            "files": {"workspace.yaml": 'tasks:\n  - "{task}"\nflows:\n  - "{contract.flow}"\ntimeout: {seconds_left}\n'},
            "prepare": [sys.executable, str(fake), "prepare"],
            "launch": [sys.executable, str(fake), "run"],
            "agent_dir": cell + "/",
            "seeds_dir": f"repo/{SEEDS_DIR}",
            "done_marker": cell + "/.runs/done",
            "result": {"kind": "command", "argv": [sys.executable, str(fake), "collect", "{output}", "{root}"]},
        }, seeds)
        request["config"]["cell"]["driver"]["hours"]["block"] = 0.01
        env = {
            "FAKE_CELL_MODE": mode, "FAKE_TASK_MD": str(tmp / "TASK.md"),
            "FAKE_WORKLOADS": "w1,w2", "FAKE_BENCH_SHA": "b" * 64,
        }
        return request, contract, env

    def run_campaign(self, request, env=None):
        import os

        env = env or {}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            return Campaign(request, threading.Event(), tick_s=0.05).run()
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def command_cell(self, tmp, finish_on, check):
        tmp = Path(tmp)
        (tmp / "TASK.md").write_text(TASK_MD)
        script = "import json,sys,pathlib; pathlib.Path(sys.argv[1]).write_text(json.dumps(" + check + "))"
        request, _ = base_request(tmp, {
            "files": {"TASK.md": "@" + str(tmp / "TASK.md")},
            "launch": [sys.executable, "-c", "import pathlib; p=pathlib.Path('launches'); p.write_text(p.read_text() + 'x' if p.exists() else 'x')"],
            "result": {"kind": "command", "argv": [sys.executable, "-c", script, "{output}"]},
            "finish_on": finish_on,
        })
        request["config"]["cell"]["driver"]["hours"]["block"] = 0.02
        return request

    def test_finish_on_result_stops_after_the_first_passing_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = self.command_cell(tmp, "result", '{"kernel_exports": [{"path": "p", "sha256": "s"}]}')
            result = self.run_campaign(request, {})
            self.assertEqual(result["status"], "ok", result.get("reason"))
            self.assertEqual((Path(tmp) / "attempt" / "cell" / "launches").read_text(), "x")

    def test_repeated_idle_exits_end_the_cell_before_the_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = self.command_cell(tmp, "deadline", '{"kernel_exports": []}')
            started = time.time()
            result = self.run_campaign(request, {})
            self.assertEqual(result["status"], "failed")
            self.assertEqual((Path(tmp) / "attempt" / "cell" / "launches").read_text(), "x" * 5)
            self.assertLess(time.time() - started, 0.02 * 3600 / 2)

    def test_cell_restarts_and_takes_best_passing_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            request, _contract, env = self.cell_request(tmp)
            result = self.run_campaign(request, env)
            self.assertEqual(result["status"], "ok", result.get("reason"))
            self.assertEqual(result["best"]["submission_id"], "s-best", "best passing, not the failing 1.90")
            root = Path(request["output_path"]).parent / "cell"
            self.assertEqual((root / "runs.count").read_text(), "2", "exit 137 restarts the launch")
            self.assertIn("restarting", (root / "supervise.log").read_text())
            self.assertRegex((root / "workspace.yaml").read_text(), r"timeout: \d+")

    def test_cell_models_come_from_the_driver_and_land_in_the_result(self):
        """r2 hard-coded the cell models in a launch template and changed them mid-run."""
        with tempfile.TemporaryDirectory() as tmp:
            request, _contract, env = self.cell_request(tmp)
            driver = request["config"]["cell"]["driver"]
            driver["agents"] = {"worker": "model-w", "reviewer": "model-r"}
            driver["files"]["agents.txt"] = "-a {agent.worker} -a {agent.reviewer}\n"
            result = self.run_campaign(request, env)
            rendered = (Path(request["output_path"]).parent / "cell" / "agents.txt").read_text()
        self.assertEqual(result["status"], "ok", result.get("reason"))
        self.assertEqual(rendered, "-a model-w -a model-r\n")
        self.assertEqual(result["agent_models"], {"worker": "model-w", "reviewer": "model-r"})

    def test_foreign_agents_md_stops_before_any_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            request, _contract, env = self.cell_request(tmp, mode="foreign")
            with self.assertRaisesRegex(ValueError, "other-site-model"):
                self.run_campaign(request, env)
            self.assertFalse((Path(request["output_path"]).parent / "cell" / "runs.count").exists())

    def test_seed_repo_cell_with_collector(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "experiment-repo"
            repo.mkdir()
            (repo / "README.md").write_text("experiment repo\n")
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "seed"],
                check=True,
            )
            (Path(tmp) / "flow.py").write_text(FAKE_FLOW)
            (Path(tmp) / "collect.py").write_text(COLLECT)
            export = Path(tmp) / "prev" / "exports" / "solution" / "kernel.py"
            export.parent.mkdir(parents=True)
            export.write_text("# moe best\n")
            seed = {
                "name": "block-moe", "source": "l.r1.block.moe", "submission_id": "44a81d87",
                "all_geomean": "1.194", "kernel_exports": [{"path": str(export), "sha256": "x"}],
            }
            request, contract = base_request(tmp, {
                "seed": {"source": str(repo)},
                "launch": [sys.executable, str(Path(tmp) / "flow.py")],
                "result": {"kind": "command", "argv": [sys.executable, str(Path(tmp) / "collect.py"), "{output}"]},
            }, seeds=[seed])
            for name, text in (("TASK.md", TASK_MD), ("AGENTS.md", "# rendered\n")):
                path = Path(tmp) / name
                path.write_text(text)
                contract[name.split(".")[0].lower() + "_md"] = {"path": str(path), "sha256": "x"}
            result = self.run_campaign(request)
            self.assertEqual(result["status"], "ok", result.get("reason"))
            cell = Path(request["output_path"]).parent / "cell"
            launches = int((cell / "launches").read_text())
            self.assertGreaterEqual(launches, 2, "a launch that exits before the deadline is restarted")
            self.assertEqual(result["best"]["submission_id"], f"run{launches}")
            self.assertEqual(
                (cell / SEEDS_DIR / "block-moe/solution/kernel.py").read_text(), "# moe best\n"
            )
            self.assertIn("44a81d87", (cell / SEEDS_DIR / "SEEDS.md").read_text())
            self.assertTrue((cell / ".git").is_dir(), "the cell is a clone of the seed repository")


class StandaloneCellTests(unittest.TestCase):
    def test_run_cell_from_an_experiment_config(self):
        import subprocess

        from e2e_harness.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            repo = tmp / "model"
            repo.mkdir()
            (repo / "README.md").write_text("model fork\n")
            (repo / "notes").mkdir()
            (repo / "notes" / "log.md").write_text("round 4 turn 15: budget closed\n")
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=test", "commit", "-qm", "seed"],
                check=True,
            )
            (tmp / "flow.py").write_text(FAKE_FLOW)
            (tmp / "collect.py").write_text(COLLECT)
            (tmp / "budget.yaml.in").write_text("budget:\n  hours: {hours_left}\n  gpus: {gpus}\n")
            cfg = demo_cfg(tmp)
            cfg["model"]["repo"] = str(repo)
            for name in ("wiki", "profiling"):
                (tmp / "skills" / name).mkdir(parents=True)
                (tmp / "skills" / name / "SKILL.md").write_text(f"# {name}\n")
            cfg["skills"] = {"cell": [{"id": n, "path": str(tmp / "skills" / n)} for n in ("wiki", "profiling")]}
            cfg["cell"]["preflight"] = {"required_skills": ["wiki", "profiling"]}
            cfg["cell"]["skill_links"] = [".agent/skills"]
            cfg["cell"]["driver"] = {
                "hours": {"block": 0.0008, "layer": 0.0008},
                "setup_seconds": 60,
                "seed": {"source": "{model}", "drop": ["notes"]},
                "files": {"budget.yaml": "@budget.yaml.in"},
                "launch": [sys.executable, str(tmp / "flow.py")],
                "result": {"kind": "command", "argv": [sys.executable, str(tmp / "collect.py"), "{output}"]},
            }
            write_json(tmp / "campaign.json", cfg)
            (tmp / "TASK.md").write_text(TASK_MD)
            (tmp / "AGENTS.md").write_text("# rendered\n")
            patch = tmp / "moe.patch"
            patch.write_text("--- a\n+++ b\n")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = main([
                    "cell", str(tmp / "campaign.json"), "--stage", "layer", "--task-id", "k-moe",
                    "--task-md", str(tmp / "TASK.md"), "--agents-md", str(tmp / "AGENTS.md"),
                    "--out", str(tmp / "attempt"), "--seed", f"block-moe={patch}", "--tick", "0.05",
                    "--gpus", "3",
                ])
            self.assertEqual(rc, 0)
            cell = tmp / "attempt" / "cell"
            self.assertEqual(read_json(tmp / "attempt" / "result.json")["status"], "ok")
            self.assertRegex((cell / "budget.yaml").read_text(), r"hours: 0\.\d+\n  gpus: 3\n")
            self.assertTrue((cell / SEEDS_DIR / "block-moe/moe.patch").is_file())
            self.assertEqual((cell / "TASK.md").read_text(), TASK_MD)
            for name in ("wiki", "profiling"):
                self.assertTrue((cell / ".e2etool-skills" / name / "SKILL.md").is_file(), name)
                self.assertTrue((cell / ".agent/skills" / name / "SKILL.md").is_file(), name)
            self.assertIn(
                f"Read {cell.resolve()}/.e2etool-skills/INDEX.md", (cell / "AGENTS.md").read_text(),
                "a host cell's agents read skills at their host path",
            )
            self.assertIn(".e2etool-skills/", (cell / ".git/info/exclude").read_text())
            status = subprocess.run(["git", "-C", str(cell), "status", "--porcelain"], capture_output=True, text=True).stdout
            self.assertNotIn("e2etool-skills", status)
            self.assertNotIn(".agent", status)
            self.assertNotIn("budget.yaml", status, "rendered driver files are excluded")
            self.assertNotIn("supervise.log", status)
            self.assertFalse((cell / "notes" / "log.md").exists(), "earlier-round notes are dropped")

    def test_required_skills_must_be_configured_and_staged(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = demo_cfg(tmp)
            cfg["cell"]["preflight"] = {"required_skills": ["wiki"]}
            write_json(Path(tmp) / "c.json", cfg)
            with self.assertRaisesRegex(ValueError, "not configured in skills.cell"):
                load_config(Path(tmp) / "c.json")
        with tempfile.TemporaryDirectory() as tmp:
            from e2e_harness.cell_driver import preflight_cell

            cell = Path(tmp)
            (cell / "TASK.md").write_text(TASK_MD)
            with self.assertRaisesRegex(ValueError, "required skill wiki is not staged"):
                preflight_cell(cell, {"task_sections": ["Objective"], "required_skills": ["wiki"]})


class SupervisorDecisionTests(unittest.TestCase):
    def watch(self, **kw):
        base = {"now": 0, "deadline": 3600, "launcher_alive": True, "done": False, "rounds_gained": 0}
        return Watch(**{**base, **kw})

    def test_table(self):
        cases = [
            ({}, True, "tick"),
            ({"launcher_alive": False}, True, "start"),
            ({"now": 3600}, True, "stop"),
            ({"done": True, "launcher_alive": False}, True, "continue"),
            ({"done": True, "launcher_alive": True}, True, "wait"),
            ({"done": True, "now": 3300}, True, "finish"),
            ({"rounds_gained": 5}, True, "pause"),
            ({"rounds_gained": 5}, False, "tick"),
            ({"launcher_alive": False, "result_ok": True}, True, "finish"),
            ({"launcher_alive": False, "idle_exits": 5}, False, "finish"),
            ({"launcher_alive": False, "idle_exits": 4}, False, "start"),
            ({"launcher_alive": True, "idle_exits": 5}, False, "tick"),
        ]
        for kw, can_probe, expected in cases:
            self.assertEqual(decide(self.watch(**kw), DRIVER_CFG, can_probe), expected, kw)

    def test_only_dot_in_files_are_rendered(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "tool.py").write_text('print(f"{task}: x")\n')
            (tmp / "run.sh.in").write_text("cd {root}\n")
            request, _ = base_request(tmp, {"launch": ["true"], "result": {"kind": "command", "argv": ["true"]},
                                            "files": {"tool.py": "@" + str(tmp / "tool.py"), "run.sh": "@" + str(tmp / "run.sh.in")}})
            campaign = Campaign(request, threading.Event())
            campaign.root.mkdir(parents=True)
            campaign.render_files(60)
            self.assertEqual((campaign.root / "tool.py").read_text(), 'print(f"{task}: x")\n')
            self.assertEqual((campaign.root / "run.sh").read_text(), f"cd {campaign.root}\n")

    def test_placeholders(self):
        self.assertEqual(render("{task}/{contract.flow}/0", {"task": "t", "contract.flow": "f/x"}), "t/f/x/0")

    def test_vars_reach_rendered_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            request, _ = base_request(tmp, {"vars": {"flow": "a"}, "launch": ["true"], "result": {"kind": "command", "argv": ["true"]}})
            self.assertEqual(Campaign(request, threading.Event()).values(0)["var.flow"], "a")
            request["vars"] = {"flow": "b"}
            self.assertEqual(Campaign(request, threading.Event()).values(0)["var.flow"], "b")

    def test_device_picked_through_a_var_is_refused_at_config_load(self):
        """r2's vars.gpu was a constant 0, so three cells shared GPU 0 and waited 5105 s on its lock."""
        from e2e_harness.cell_driver import normalize_cell

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "AGENTS.md.in").write_text("# agents\n")
            line = "exec gpu-lock.sh shared docker run --rm --gpus '\"device={%s}\"' image\n"

            def load(template, **driver):
                (tmp / "run.sh.in").write_text(template)
                cfg = {"budget": {}, "cell": {"agents_template": str(tmp / "AGENTS.md.in"), "driver": {
                    "hours": {"block": 1, "layer": 1}, "launch": ["bash", "run.sh"],
                    "files": {"run.sh": "@run.sh.in"}, "result": {"kind": "command", "argv": ["true"]},
                    **driver}}}
                normalize_cell(cfg, tmp, {"command"})

            with self.assertRaisesRegex(ValueError, r"files\[run.sh\] picks a device through \{var"):
                load(line % "var.slot")
            with self.assertRaisesRegex(ValueError, "env.CUDA_SLOT"):
                load(line % "gpus", env={"CUDA_SLOT": "--device={var.slot}"})
            with self.assertRaisesRegex(ValueError, "vars.gpu"):
                load(line % "gpus", vars={"gpu": "0"})
            load(line % "gpus", vars={"flow": "a"})

    def test_cell_processes_see_the_job_id_for_lock_logs(self):
        """r2's lock log named every cell attempt-1, so contention could not be traced to a cell."""
        with tempfile.TemporaryDirectory() as tmp:
            request, _ = base_request(tmp, {"launch": ["true"], "result": {"kind": "command", "argv": ["true"]}})
            self.assertEqual(Campaign(request, threading.Event()).env()["E2ETOOL_JOB_ID"], "j")


class AdmissionTests(unittest.TestCase):
    def test_wide_first_and_never_jumped(self):
        self.assertEqual(len(admit([(f"b{i}", 1) for i in range(8)], 8, 8)), 8)
        self.assertEqual(admit([("small", 1), ("wide", 8)], 8, 8), [("wide", 8)])
        self.assertEqual(admit([("small", 1), ("wide", 8)], 3, 8), [])


if __name__ == "__main__":
    unittest.main()
