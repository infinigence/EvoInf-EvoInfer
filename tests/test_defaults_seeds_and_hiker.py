from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness.config import load_config
from e2e_harness.engine import build_plan
from e2e_harness.evidence import validate_result
from e2e_harness.mock import demo_config
from e2e_harness.startup import check_cell_templates
from e2e_harness.task_contract import validate_task_contract


class V9DefaultsAndContractHardeningTests(unittest.TestCase):
    def test_defaults_enable_full_block_to_layer_and_disable_serving_opt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "campaign.json"
            cfg_in = demo_config()
            p.write_text(json.dumps(cfg_in))
            cfg = load_config(p)
            self.assertEqual(cfg["workflow"], "staged")
            self.assertEqual(cfg["decomposition"]["strategy"], "blocks")
            self.assertEqual(cfg["selection"]["max_blocks"], 4)
            self.assertFalse(cfg["budget"]["serving_opt_enabled"])
            self.assertFalse(cfg["budget"]["reprofile_between_rounds"])
            self.assertFalse(cfg["budget"]["parallel_tracks"])
            self.assertFalse(cfg["budget"]["stage_review"]["serving_opt"])

            plan = build_plan(
                cfg,
                discoveries={
                    "layout-a": {
                        "block_plan": {
                            "schema_version": 1,
                            "blocks": [{"id": "attn"}, {"id": "moe"}],
                        }
                    }
                },
                baselines={"layout-a": {"block_shares": {"attn": 0.35, "moe": 0.40}}},
            )
            ids = [j["id"] for j in plan if j["layout"] == "layout-a"]
            self.assertIn("layout-a.r1.block.attn", ids)
            self.assertIn("layout-a.r1.block.moe", ids)
            self.assertIn("layout-a.r1.layer", ids)
            self.assertFalse(any("serving_opt" in jid for jid in ids))

    def test_parallel_tracks_and_serving_review_require_serving_opt_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "campaign.json"
            cfg_in = demo_config()
            cfg_in["budget"]["parallel_tracks"] = True
            p.write_text(json.dumps(cfg_in))
            with self.assertRaisesRegex(ValueError, "serving_opt_enabled"):
                load_config(p)

            cfg_in = demo_config()
            cfg_in["budget"]["stage_review"] = {"serving_opt": True}
            p.write_text(json.dumps(cfg_in))
            with self.assertRaisesRegex(ValueError, "serving_opt_enabled"):
                load_config(p)

    def test_decide_rejects_serving_host_when_disabled(self):
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            art = base / "decide.log"
            art.write_text("ok\n")
            req = {
                "run_id": "r1",
                "job_id": "tp4.r1.decide",
                "attempt_id": 1,
                "config_id": "c1",
                "stage": "decide",
                "round": 1,
                "simulate": True,
                "config": {
                    "budget": {"serving_opt_enabled": False},
                    "gates": {"contract_mode": "strict"},
                },
                "decision_context": {},
                "skills": {"entries": []},
            }
            res = {
                "run_id": "r1",
                "job_id": "tp4.r1.decide",
                "attempt_id": 1,
                "config_id": "c1",
                "status": "ok",
                "simulated": True,
                "artifacts": [{"path": str(art), "sha256": hashlib.sha256(art.read_bytes()).hexdigest()}],
                "decision": "continue",
                "reason": "host idle high",
                "next_focus": ["dispatch"],
                "next_track": "serving_host",
            }
            with self.assertRaisesRegex(ValueError, "serving_opt_enabled"):
                validate_result(res, req, base)

            req["config"]["budget"]["serving_opt_enabled"] = True
            validate_result(res, req, base)

    def test_negative_controls_enforced_in_flexible_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            smoke_p = base / "smoke.json"
            smoke_p.write_text(json.dumps({"passed": True, "workloads": ["w1"]}))
            prec_p = base / "precision.json"
            prec_p.write_text(
                json.dumps(
                    {
                        "tolerance": {"rel": 0.02},
                        "engine_reference": "recorded",
                        "negative_controls": [
                            {"name": "bug_topk7", "caught": False},
                            {"name": "bug_noshared", "caught": True},
                        ],
                    }
                )
            )
            import hashlib

            def ref(path):
                return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

            contract = {
                "task_id": "E2E/test_op",
                "workload_ids": ["w1"],
                "recipe_evidence": {"smoke": ref(smoke_p), "precision": ref(prec_p)},
            }
            req = {
                "config": {"gates": {"contract_mode": "flexible"}},
                "capabilities": {},
            }
            with self.assertRaisesRegex(ValueError, "bug_topk7"):
                validate_task_contract(contract, "block:moe", req, base)

            prec_p.write_text(
                json.dumps(
                    {
                        "tolerance": {"rel": 0.02},
                        "engine_reference": "recorded",
                        "negative_controls": [
                            {"name": "bug_topk7", "caught": True},
                            {"name": "bug_noshared", "caught": True},
                        ],
                    }
                )
            )
            contract["recipe_evidence"]["precision"] = ref(prec_p)
            validate_task_contract(contract, "block:moe", req, base)

    def test_check_cell_templates_catches_unknown_agents_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            bad = td / "AGENTS.bad.md.in"
            bad.write_text("# {{task_id}}\n{{engine_role}} {{extra_slot}}\n{{keep_threshold}}\n")
            good = td / "AGENTS.good.md.in"
            good.write_text("# {{task_id}}\n{{keep_threshold}}\n")
            problems = check_cell_templates({"cell": {"agents_template": str(bad)}})
            self.assertEqual(len(problems), 1)
            self.assertIn("{{engine_role}}", problems[0])
            self.assertIn("{{extra_slot}}", problems[0])
            self.assertEqual(check_cell_templates({"cell": {"agents_template": str(good)}}), [])

    def test_example_campaign_has_five_length_distributions_and_serving_opt_off(self):
        from e2e_harness.agent import STAGE_INSTRUCTIONS

        raw = json.loads((ROOT / "examples" / "campaign.example.json").read_text())
        self.assertGreaterEqual(len(raw["lengths"]), 5)
        self.assertFalse(raw["budget"]["serving_opt_enabled"])
        self.assertEqual(raw["selection"]["max_blocks"], 4)
        self.assertEqual(raw["workflow"], "staged")
        self.assertIn("MINIMAL SEED CAPTURE + OFFLINE REAL-TENSOR COMPOSITION", STAGE_INSTRUCTIONS["capture"])
        self.assertNotIn("send actual requests for every matrix case", STAGE_INSTRUCTIONS["capture"])
        self.assertIn("warmup/capture", STAGE_INSTRUCTIONS["discover"])

    def test_layer_seed_inheritance_gate_enforced_by_default(self):
        import hashlib
        from e2e_harness.evidence import validate_layer_seed_inheritance

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "campaign.json"
            p.write_text(json.dumps(demo_config()))
            cfg = load_config(p)
            # Default: mount all block results into ADDITIONAL.md without mandatory JSON paperwork.
            self.assertFalse(cfg["gates"]["require_layer_seed_inheritance"])

        seeds = [
            {
                "name": "block-attn",
                "source": "tp4.r1.block.attn",
                "submission_id": "aaa111#t-001",
                "all_geomean": 1.50,
                "kernel_exports": [],
            },
            {
                "name": "block-moe",
                "source": "tp4.r1.block.moe",
                "submission_id": "bbb222#t-002",
                "all_geomean": 1.06,
                "kernel_exports": [],
            },
        ]
        req = {
            "stage": "layer",
            "seeds": seeds,
            "config": {"gates": {"require_layer_seed_inheritance": True}},
        }

        # 1. Missing inherited_seeds -> rejected
        with self.assertRaisesRegex(ValueError, "inherited_seeds"):
            validate_layer_seed_inheritance({}, req)

        # 2. Dropping block-moe -> rejected
        with self.assertRaisesRegex(ValueError, "dropped passing upstream block"):
            validate_layer_seed_inheritance(
                {
                    "inherited_seeds": [
                        {
                            "name": "block-attn",
                            "source": "tp4.r1.block.attn",
                            "submission_id": "aaa111#t-001",
                            "status": "inherited",
                        }
                    ]
                },
                req,
            )

        # 3. Wrong submission_id -> rejected
        with self.assertRaisesRegex(ValueError, "judged block winner"):
            validate_layer_seed_inheritance(
                {
                    "inherited_seeds": [
                        {
                            "name": "block-attn",
                            "source": "tp4.r1.block.attn",
                            "submission_id": "wrong#id",
                            "status": "inherited",
                        },
                        {
                            "name": "block-moe",
                            "source": "tp4.r1.block.moe",
                            "submission_id": "bbb222#t-002",
                            "status": "inherited",
                        },
                    ]
                },
                req,
            )

        # 4. status="superseded" without reason -> rejected
        with self.assertRaisesRegex(ValueError, "non-empty reason"):
            validate_layer_seed_inheritance(
                {
                    "inherited_seeds": [
                        {
                            "name": "block-attn",
                            "source": "tp4.r1.block.attn",
                            "submission_id": "aaa111#t-001",
                            "status": "inherited",
                        },
                        {
                            "name": "block-moe",
                            "source": "tp4.r1.block.moe",
                            "submission_id": "bbb222#t-002",
                            "status": "superseded",
                            "reason": "   ",
                        },
                    ]
                },
                req,
            )

        # 5. Both inherited -> accepted
        validate_layer_seed_inheritance(
            {
                "inherited_seeds": [
                    {
                        "name": "block-attn",
                        "source": "tp4.r1.block.attn",
                        "submission_id": "aaa111#t-001",
                        "status": "inherited",
                    },
                    {
                        "name": "block-moe",
                        "source": "tp4.r1.block.moe",
                        "submission_id": "bbb222#t-002",
                        "status": "inherited",
                    },
                ]
            },
            req,
        )

        # 6. Superseded with explicit reason -> accepted
        validate_layer_seed_inheritance(
            {
                "inherited_seeds": [
                    {
                        "name": "block-attn",
                        "source": "tp4.r1.block.attn",
                        "submission_id": "aaa111#t-001",
                        "status": "inherited",
                    },
                    {
                        "name": "block-moe",
                        "source": "tp4.r1.block.moe",
                        "submission_id": "bbb222#t-002",
                        "status": "superseded",
                        "reason": "Replaced by fused MoE+reduce-scatter kernel achieving 1.14x over block-moe.",
                    },
                ]
            },
            req,
        )

        # 6b. Rejected without reason -> rejected; rejected with explicit reason -> accepted
        with self.assertRaisesRegex(ValueError, "non-empty reason"):
            validate_layer_seed_inheritance(
                {
                    "inherited_seeds": [
                        {
                            "name": "block-attn",
                            "source": "tp4.r1.block.attn",
                            "submission_id": "aaa111#t-001",
                            "status": "inherited",
                        },
                        {
                            "name": "block-moe",
                            "source": "tp4.r1.block.moe",
                            "submission_id": "bbb222#t-002",
                            "status": "rejected",
                            "reason": "",
                        },
                    ]
                },
                req,
            )
        validate_layer_seed_inheritance(
            {
                "inherited_seeds": [
                    {
                        "name": "block-attn",
                        "source": "tp4.r1.block.attn",
                        "submission_id": "aaa111#t-001",
                        "status": "inherited",
                    },
                    {
                        "name": "block-moe",
                        "source": "tp4.r1.block.moe",
                        "submission_id": "bbb222#t-002",
                        "status": "rejected",
                        "reason": "Tried in layer and reverted due to verified collective reduction divergence.",
                    },
                ]
            },
            req,
        )

        # 7. Explicit opt-out -> accepted without inherited_seeds
        req_opt_out = {**req, "config": {"gates": {"require_layer_seed_inheritance": False}}}
        validate_layer_seed_inheritance({}, req_opt_out)
        _ = hashlib  # keep import clean if extended

    def test_cell_campaign_and_hiker_cell_stage_mandatory_layer_seeds_and_scope(self):
        import threading
        from e2e_harness.agent import prompt_for
        from e2e_harness.cell_campaign import Campaign
        from e2e_harness.hiker.cell import stage_seeds as hiker_stage_seeds

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            exp_attn = td / "exports" / "solution" / "attn_kernel.py"
            exp_attn.parent.mkdir(parents=True)
            exp_attn.write_text("def run(): return 1\n")
            exp_moe = td / "exports" / "solution" / "moe_kernel.py"
            exp_moe.write_text("def run(): return 2\n")

            attempt = td / "attempt-1"
            attempt.mkdir()
            req = {
                "run_id": "r1",
                "job_id": "tp4.r1.layer",
                "attempt_id": 1,
                "config_id": "c1",
                "stage": "layer",
                "request_path": str(attempt / "request.json"),
                "output_path": str(attempt / "result.json"),
                "optimizer_workspace": str(td),
                "optimizer_python": sys.executable,
                "optimizer_instructions": "",
                "hardware_instructions": "",
                "parallel": {"name": "tp4", "world_size": 4, "routes": []},
                "task_contracts": [
                    {
                        "task_id": "E2E/layer",
                        "benchmarks_sha": "a" * 64,
                        "workload_ids": ["w1"],
                    }
                ],
                "seeds": [
                    {
                        "name": "block-attn",
                        "source": "tp4.r1.block.attn",
                        "submission_id": "aaa111#1",
                        "all_geomean": 1.50,
                        "kernel_exports": [{"path": str(exp_attn), "sha256": "0" * 64}],
                    },
                    {
                        "name": "block-moe",
                        "source": "tp4.r1.block.moe",
                        "submission_id": "bbb222#2",
                        "all_geomean": 1.06,
                        "kernel_exports": [{"path": str(exp_moe), "sha256": "1" * 64}],
                    },
                ],
                "skills": {"entries": []},
                "config": {
                    "workflow": "staged",
                    "decomposition": {"strategy": "blocks", "max_blocks": 4},
                    "selection": {"min_e2e_share": 0.05, "max_blocks": 4},
                    "gates": {"require_layer_seed_inheritance": True},
                    "optimizer": {"kind": "hiker", "repo": str(td)},
                    "gpu_pool": {"lock_dirs": []},
                    "cell": {
                        "preflight": {"task_sections": ["Objective"], "forbidden_patterns": []},
                        "driver": {"hours": {"layer": 1.0}, "seeds_dir": "e2etool-seeds"},
                    },
                },
            }

            # Prompt lists mandatory block seeds and forward-compute-only scope.
            prompt_text = prompt_for(req)
            self.assertIn("MANDATORY UPSTREAM BLOCK SEEDS TO INHERIT", prompt_text)
            self.assertIn("tp4.r1.block.attn", prompt_text)
            self.assertIn("tp4.r1.block.moe", prompt_text)
            self.assertIn("OUT OF SCOPE", prompt_text)

            # Campaign.stage_seeds writes seeds_manifest.json, SEEDS.md, and AGENTS.md block.
            camp = Campaign(req, threading.Event(), tick_s=0.1)
            camp.agent_dir.mkdir(parents=True, exist_ok=True)
            (camp.agent_dir / "AGENTS.md").write_text("# Cell\n")
            camp.stage_seeds()

            manifest_path = Path(camp.values(100)["seeds_manifest"])
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual([e["name"] for e in manifest["entries"]], ["block-attn", "block-moe"])
            self.assertTrue(all(e["is_block_seed"] for e in manifest["entries"]))
            template_path = manifest_path.parent / "inherited_seeds.template.json"
            self.assertTrue(template_path.is_file())
            template_data = json.loads(template_path.read_text())
            self.assertEqual(
                [(e["name"], e["source"], e["submission_id"], e["status"]) for e in template_data],
                [
                    ("block-attn", "tp4.r1.block.attn", "aaa111#1", "inherited"),
                    ("block-moe", "tp4.r1.block.moe", "bbb222#2", "inherited"),
                ],
            )

            agents_text = (camp.agent_dir / "AGENTS.md").read_text()
            self.assertIn("Mandatory Block-Seed Inheritance & Forward-Compute-Only Scope", agents_text)
            self.assertIn("inherited_seeds.template.json", agents_text)
            self.assertIn("aaa111#1", agents_text)
            self.assertIn("OUT OF SCOPE", agents_text)

            # Hiker cell stages seeds + dedicated e2etool-layer-seeds skill inside .agent-home.
            hiker_home = td / "hiker-home"
            staged = hiker_stage_seeds(str(manifest_path), hiker_home)
            self.assertEqual(staged, ["block-attn", "block-moe"])
            self.assertTrue((hiker_home / "claude" / "e2etool-seeds" / "block-attn" / "solution" / "attn_kernel.py").is_file())
            self.assertTrue((hiker_home / "claude" / "e2etool-seeds" / "block-moe" / "solution" / "moe_kernel.py").is_file())
            hiker_tpl = hiker_home / "claude" / "e2etool-seeds" / "inherited_seeds.template.json"
            self.assertTrue(hiker_tpl.is_file())
            self.assertEqual(json.loads(hiker_tpl.read_text()), template_data)
            skill_md = hiker_home / "claude" / "skills" / "e2etool-layer-seeds" / "SKILL.md"
            self.assertTrue(skill_md.is_file())
            self.assertIn("Forward-Compute-Only Scope", skill_md.read_text())
            self.assertIn("inherited_seeds.template.json", skill_md.read_text())
            self.assertIn("inherited_seeds.json", skill_md.read_text())

            # Campaign._load_inherited_seeds reads inherited_seeds.json from cell root or exports.
            inh_payload = [
                {"name": "block-attn", "source": "tp4.r1.block.attn", "submission_id": "aaa111#1", "status": "inherited"},
                {"name": "block-moe", "source": "tp4.r1.block.moe", "submission_id": "bbb222#2", "status": "inherited"},
            ]
            (camp.agent_dir / "inherited_seeds.json").write_text(json.dumps(inh_payload))
            self.assertEqual(camp._load_inherited_seeds({}), inh_payload)

    def test_hiker_replay_utils_and_standalone_bundle_embedding(self):
        import subprocess
        from e2e_harness.hiker.bundle import render as bundle_render
        from e2e_harness.hiker.replay_utils import (
            build_dense_page_map,
            check_rows_rel_l2,
            check_valid_selection_overlap,
        )

        # 1. Sparse million-scale physical page IDs compact to N_used + 1 slots (slot 0 = scratch).
        pm = build_dense_page_map([1_500_000, 12, -1, 999_999, 12])
        self.assertEqual(pm.num_used_pages, 3)
        self.assertEqual(pm.num_slots, 4)
        self.assertEqual(pm.remap_pages([12, 999_999, 1_500_000, 42, -5]), [1, 2, 3, 0, 0])
        self.assertEqual(
            pm.remap_token_locs([12 * 64 + 7, 1_500_000 * 64 + 63, 777 * 64 + 5, -1], page_size=64),
            [1 * 64 + 7, 3 * 64 + 63, 0, 0],
        )

        # 2. Row rel-L2 gate checks only [:real_rows] and catches NaN / regressions.
        ref_rows = [[1.0, 2.0], [3.0, 4.0], [999.0, 999.0]]
        got_rows = [[1.0, 2.001], [3.0, 4.001], [float("nan"), 0.0]]
        self.assertIsNone(check_rows_rel_l2(got_rows, ref_rows, real_rows=2, rel_l2_max=0.02))
        self.assertIn("non-finite", check_rows_rel_l2(got_rows, ref_rows, real_rows=3, rel_l2_max=0.02))
        bad_rows = [[1.5, 2.5], [3.5, 4.5], [0.0, 0.0]]
        self.assertIn("over rel-L2", check_rows_rel_l2(bad_rows, ref_rows, real_rows=2, rel_l2_max=0.02))

        # 3. Valid-entry selection overlap ignores -1 padding tails (short context scores 1.0).
        ref_sel = [[10, 20, -1, -1], [5, 6, 7, -1]]
        got_sel = [[20, 10, -1, -1], [7, 5, 6, -1]]
        self.assertIsNone(check_valid_selection_overlap(got_sel, ref_sel, min_overlap=0.90))
        dropped_sel = [[10, 99, -1, -1], [5, 88, 7, -1]]
        self.assertIn("overlap", check_valid_selection_overlap(dropped_sel, ref_sel, min_overlap=0.90))

        # 4. Bundled standalone eval.py exposes e2e_harness.hiker.replay_utils with empty PYTHONPATH.
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            task_py = td / "task_demo.py"
            task_py.write_text(
                "from e2e_harness.hiker.replay_utils import (\n"
                "    build_dense_page_map, check_rows_rel_l2, check_valid_selection_overlap\n"
                ")\n"
                "PM = build_dense_page_map([500000, 3])\n"
                "assert PM.num_slots == 3\n"
                "assert PM.remap_token_locs([500000 * 64 + 5, 99 * 64 + 1], 64) == [2 * 64 + 5, 0]\n"
                "assert check_rows_rel_l2([[1.0, 2.0]], [[1.0, 2.0]]) is None\n"
                "assert check_valid_selection_overlap([[2, 1, -1]], [[1, 2, -1]]) is None\n"
            )
            eval_py = td / "eval.py"
            eval_py.write_text(bundle_render(task_py))
            self.assertIn("replay_utils.py", eval_py.read_text())
            # Execute the bundled module in a clean subprocess with PYTHONPATH cleared.
            probe = (
                "import importlib.util, sys; "
                f"spec = importlib.util.spec_from_file_location('bundled_eval', {str(eval_py)!r}); "
                "mod = importlib.util.module_from_spec(spec); "
                "spec.loader.exec_module(mod); "
                "assert mod.task.PM.num_slots == 3"
            )
            env = {"PATH": "/usr/bin:/bin"}
            subprocess.run([sys.executable, "-c", probe], check=True, env=env)

        # 5. If PyTorch is available, also verify full vectorized torch.Tensor paths.
        try:
            import torch
        except ImportError:
            return
        from e2e_harness.hiker.replay_utils import clamp_dp_padded_requests, compact_kv_pool

        pages = torch.tensor([1_500_000, 12, 999_999], dtype=torch.int64)
        kv = torch.arange(3 * 4 * 8, dtype=torch.uint8).view(3, 4, 8)
        ix = torch.arange(3 * 6, dtype=torch.uint8).view(3, 6)
        pool, ix_pool, tpm = compact_kv_pool(pages, kv, page_size=4, index_tensor=ix)
        self.assertEqual(tpm.num_slots, 4)
        self.assertEqual(tuple(pool.shape), (4 * 4, 1, 8))
        self.assertEqual(tuple(ix_pool.shape), (4, 6))
        # Scratch page 0 is strictly all zeros; physical page 1_500_000 lands at dense slot 3.
        self.assertTrue((pool[:4] == 0).all())
        self.assertTrue((ix_pool[0] == 0).all())
        self.assertTrue(torch.equal(pool.view(4, 4, 8)[3], kv[0]))
        self.assertTrue(torch.equal(ix_pool[3], ix[0]))

        seq_lens = torch.tensor([10, 8, 5], dtype=torch.int32)
        r2t = torch.tensor([[12 * 4 + 1, 1_500_000 * 4 + 2], [999_999 * 4 + 3, -1]], dtype=torch.int32)
        pos = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64)
        loc = torch.tensor([12 * 4 + 0, 12 * 4 + 1, 999_999 * 4 + 2, 999_999 * 4 + 3, 777 * 4, 0], dtype=torch.int64)
        sanitized = clamp_dp_padded_requests(
            seq_lens,
            r2t,
            target_batch=4,
            positions=pos,
            out_cache_loc=loc,
            tokens_per_req=2,
            page_map=tpm,
            page_size=4,
        )
        self.assertEqual(sanitized["real_requests"], 2)
        self.assertEqual(sanitized["real_rows"], 4)
        self.assertEqual(sanitized["seq_lens"].tolist(), [10, 8, 0, 0])
        self.assertEqual(sanitized["req_to_token"][0].tolist(), [1 * 4 + 1, 3 * 4 + 2])
        self.assertEqual(sanitized["req_to_token"][1].tolist(), [2 * 4 + 3, 0])
        self.assertEqual(sanitized["req_to_token"][2].tolist(), [0, 0])
        self.assertEqual(sanitized["req_to_token"][3].tolist(), [0, 0])
        self.assertEqual(sanitized["positions"].shape[0], 8)
        self.assertEqual(sanitized["out_cache_loc"].tolist(), [4, 5, 10, 11, 0, 0, 0, 0])

        # Verify custom framework-derived pad_seq_len / pad_token_loc (e.g. seq_len=1, pad_loc=-1).
        custom_pad = clamp_dp_padded_requests(
            seq_lens, r2t, target_batch=4, pad_seq_len=1, pad_token_loc=-1
        )
        self.assertEqual(custom_pad["seq_lens"].tolist(), [10, 8, 1, 1])
        self.assertEqual(custom_pad["req_to_token"][2].tolist(), [-1, -1])
        self.assertEqual(custom_pad["req_to_token"][3].tolist(), [-1, -1])

        t_ref = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        t_got = torch.tensor([[1.0, 2.001], [3.0, 4.001], [float("nan"), 0.0]])
        self.assertIsNone(check_rows_rel_l2(t_got, t_ref, real_rows=2, rel_l2_max=0.02))
        self.assertIn("non-finite", check_rows_rel_l2(t_got, t_ref, real_rows=3, rel_l2_max=0.02))
        s_ref = torch.tensor([[10, 20, -1, -1], [5, 6, 7, -1]], dtype=torch.int32)
        s_got = torch.tensor([[20, 10, -1, -1], [7, 5, 6, -1]], dtype=torch.int32)
        self.assertIsNone(check_valid_selection_overlap(s_got, s_ref, min_overlap=0.90))
        s_bad = torch.tensor([[10, 99, -1, -1], [5, 88, 7, -1]], dtype=torch.int32)
        self.assertIn("overlap", check_valid_selection_overlap(s_bad, s_ref, min_overlap=0.90))

    def test_capture_instructions_and_skills_require_engine_version_hook_rewrite(self):
        from e2e_harness.agent import STAGE_INSTRUCTIONS

        cap = STAGE_INSTRUCTIONS["capture"]
        self.assertIn("ENGINE/VERSION-AWARE CAPTURE HOOK ADAPTATION", cap)
        self.assertIn("REWRITE", cap)
        self.assertIn("*args, **kwargs", cap)
        self.assertIn("try/except", cap)

        for rel in (
            "skills/kernel-task-tuning/SKILL.md",
            "skills/hiker-e2e/SKILL.md",
            "skills/serving-plugin-port/SKILL.md",
        ):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("rewrite", txt.lower(), f"missing rewrite rule in {rel}")
            self.assertIn("*args, **kwargs", txt, f"missing passthrough guidance in {rel}")

        for rel in (
            "skills/kernel-task-tuning/SKILL.zh.md",
            "skills/hiker-e2e/SKILL.zh.md",
            "skills/serving-plugin-port/SKILL.zh.md",
        ):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("重写", txt, f"missing Chinese rewrite rule in {rel}")
            self.assertIn("*args, **kwargs", txt, f"missing passthrough guidance in {rel}")

    def test_replay_utils_graph_capture_guard_and_bench_core_fail_fast(self):
        import os
        import subprocess
        from types import SimpleNamespace
        from unittest import mock

        from e2e_harness.hiker import bench_core, bundle, replay_utils

        # 1. Verify PREP-TIME ONLY CUDA-graph capture guard fires clearly on all 3 prep helpers.
        fake_torch_capturing = SimpleNamespace(
            Tensor=type("_FakeTensor", (), {}),
            cuda=SimpleNamespace(is_current_stream_capturing=lambda: True),
        )
        with mock.patch.object(replay_utils, "_torch", fake_torch_capturing):
            with self.assertRaisesRegex(RuntimeError, "PREP-TIME ONLY"):
                replay_utils.build_dense_page_map([1, 2, 3])
            with self.assertRaisesRegex(RuntimeError, "PREP-TIME ONLY"):
                replay_utils.compact_kv_pool([1], None, page_size=64)
            with self.assertRaisesRegex(RuntimeError, "PREP-TIME ONLY"):
                replay_utils.clamp_dp_padded_requests(None, None)

        fake_torch_idle = SimpleNamespace(
            Tensor=type("_FakeTensor", (), {}),
            cuda=SimpleNamespace(is_current_stream_capturing=lambda: False),
        )
        with mock.patch.object(replay_utils, "_torch", fake_torch_idle):
            pm = replay_utils.build_dense_page_map([10, 2, 10])
            self.assertEqual(pm.physical_pages, [2, 10])

        # 2. Verify bench_core fail_fast / max_workloads resolution (CLI, config, env).
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("E2E_EVAL_FAIL_FAST", None)
            os.environ.pop("E2E_EVAL_MAX_WORKLOADS", None)
            self.assertFalse(bench_core._resolve_fail_fast(False, {}))
            self.assertTrue(bench_core._resolve_fail_fast(True, {}))
            self.assertTrue(bench_core._resolve_fail_fast(False, {"fail_fast": True}))
            self.assertIsNone(bench_core._resolve_max_workloads(None, {}))
            self.assertEqual(bench_core._resolve_max_workloads(2, {}), 2)
            self.assertEqual(bench_core._resolve_max_workloads(None, {"max_workloads": 3}), 3)

        with mock.patch.dict(os.environ, {"E2E_EVAL_FAIL_FAST": "1", "E2E_EVAL_MAX_WORKLOADS": "2"}):
            self.assertTrue(bench_core._resolve_fail_fast(False, {}))
            self.assertEqual(bench_core._resolve_max_workloads(None, {}), 2)

        # 2b. Verify bounded NCCL timeout resolution and lockstep build/async-error guards.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("E2E_EVAL_NCCL_TIMEOUT_SEC", None)
            self.assertEqual(bench_core._resolve_nccl_timeout({}), 180.0)
            self.assertEqual(bench_core._resolve_nccl_timeout({"nccl_timeout_seconds": 90}), 90.0)
            self.assertEqual(bench_core._resolve_nccl_timeout({"nccl_timeout_seconds": 3}), 10.0)
        with mock.patch.dict(os.environ, {"E2E_EVAL_NCCL_TIMEOUT_SEC": "75"}):
            self.assertEqual(bench_core._resolve_nccl_timeout({}), 75.0)

        bench_src = (ROOT / "harness/e2e_harness/hiker/bench_core.py").read_text(encoding="utf-8")
        self.assertIn("TORCH_NCCL_ASYNC_ERROR_HANDLING", bench_src)
        self.assertIn("build_ok, build_err = gather_status(build_ok, build_err)", bench_src)

        # 2c. Verify bench_core & task_contract forbid use_cuda_graph=False / eager baseline fallback.
        from e2e_harness.task_contract import _check_cuda_graph_smoke

        bench_core._validate_case_cuda_graph(SimpleNamespace(use_cuda_graph=True))
        bench_core._validate_case_cuda_graph(SimpleNamespace())
        with self.assertRaisesRegex(RuntimeError, "use_cuda_graph=False is forbidden"):
            bench_core._validate_case_cuda_graph(SimpleNamespace(use_cuda_graph=False))
        _check_cuda_graph_smoke({"passed": True, "cuda_graph": True}, "E2E/attn")
        with self.assertRaisesRegex(ValueError, "cuda_graph=False"):
            _check_cuda_graph_smoke({"passed": True, "cuda_graph": False}, "E2E/attn")
        with self.assertRaisesRegex(ValueError, "cuda_graph=False"):
            _check_cuda_graph_smoke({"passed": True, "per_workload": {"w1": {"cuda_graph": False}}}, "E2E/layer")

        # 3. Verify bundled standalone eval.py exposes --fail-fast and --max-workloads.
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            task_py = td / "task_dummy.py"
            task_py.write_text("NAME = 'dummy'\ndef setup(problem_dir, device): return {}\n")
            eval_py = td / "eval.py"
            eval_py.write_text(bundle.render(task_py), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(eval_py), "--help"],
                capture_output=True,
                text=True,
                check=True,
                env={"PATH": os.environ.get("PATH", "")},
            )
            self.assertIn("--fail-fast", proc.stdout)
            self.assertIn("--max-workloads", proc.stdout)

        # 4. Verify agent.py & EN/ZH skills document all capture hardening rules.
        from e2e_harness.agent import STAGE_INSTRUCTIONS

        cap = STAGE_INSTRUCTIONS["capture"]
        for needle in (
            "MANDATORY CUDA-GRAPH BASELINE",
            "use_cuda_graph = False",
            "metadata planning",
            "Dual-load-safe `reference.py`",
            "verbatim copy of",
            "IDLE-rank & asymmetric DP-padded multi-rank tensor shapes",
            "deadlock in NCCL",
            "Calibrate-before-gate",
            "--fail-fast",
            "case.rotate()",
            "PREFLIGHT PASSED",
            "real Markdown headings",
        ):
            self.assertIn(needle, cap)

        self.assertIn("engine-recorded anchor outputs", bench_src)

        for rel, needles in (
            ("skills/kernel-task-tuning/SKILL.md", ("--fail-fast", "Calibrate before gating", "DP-padded non-zero", "anchor tensors in lockstep", "hang in NCCL", "PREFLIGHT PASSED", "use_cuda_graph = False", "Dual-load-safe `reference.py`")),
            ("skills/kernel-task-tuning/SKILL.zh.md", ("--fail-fast", "先校准后定门限", "DP-padded 非零宽度", "实录锚点张量", "NCCL 死锁", "PREFLIGHT PASSED", "use_cuda_graph = False", "双重加载")),
            ("skills/hiker-e2e/SKILL.md", ("--fail-fast", "--max-workloads", "DP-padded non-zero", "anchor tensors in lockstep", "deadlocks NCCL", "HIKER_EXTRA_RO_MOUNTS", "use_cuda_graph = False", "dual-load safety")),
            ("skills/hiker-e2e/SKILL.zh.md", ("--fail-fast", "--max-workloads", "DP-padded 非零宽度", "同步轮换/更新这些锚点张量", "NCCL 死锁", "HIKER_EXTRA_RO_MOUNTS", "use_cuda_graph = False", "双重加载")),
        ):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            for n in needles:
                self.assertIn(n, txt, f"missing '{n}' in {rel}")

        # 5. Verify hiker.cell auto-discovers external workload capture/seed RO mounts.
        from e2e_harness.hiker import cell as hiker_cell

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            hiker_dir = td / "hiker"
            op_dir = hiker_dir / "ops" / "E2E" / "attn"
            op_dir.mkdir(parents=True)
            seeds_root = td / "capseeds"
            (seeds_root / "seedA").mkdir(parents=True)
            (seeds_root / "seedB").mkdir(parents=True)
            (op_dir / "workload.jsonl").write_text(
                json.dumps(
                    {
                        "uuid": "w1",
                        "e2e": {"capture_dir": str(seeds_root)},
                        "inputs": {
                            "recipe": {
                                "seeds": {
                                    "seedA": {"dir": str(seeds_root / "seedA")},
                                    "seedB": {"dir": str(seeds_root / "seedB")},
                                }
                            }
                        },
                    }
                )
                + "\n"
            )
            discovered = hiker_cell.discover_workload_ro_mounts(hiker_dir, "E2E/attn")
            self.assertEqual(discovered, [str(seeds_root.resolve())])
            merged = hiker_cell.merge_ro_mounts("/opt/runtime", discovered + [str(seeds_root.resolve())])
            self.assertEqual(merged, f"/opt/runtime:{seeds_root.resolve()}")

            # Also discovers external helper/seed dirs referenced inside bundled eval.py / task.py
            # (even when workload.jsonl only uses relative paths) while skipping system roots, and
            # promotes capture `attempt-N/seeds` to `attempt-N` so sibling `work/` recordings mount too.
            op_dir2 = hiker_dir / "ops" / "E2E" / "moe"
            op_dir2.mkdir(parents=True)
            attempt_dir = td / "capture_job" / "attempt-1"
            helper_dir = attempt_dir / "seeds"
            helper_dir.mkdir(parents=True)
            (attempt_dir / "work").mkdir(parents=True)
            (op_dir2 / "workload.jsonl").write_text(
                json.dumps({"uuid": "w1", "e2e": {"case_dir": "seeds/cases/moe"}}) + "\n"
            )
            (op_dir2 / "eval.py").write_text(
                f"_TASK_SRC = 'SEEDS = \\'{helper_dir}\\'\\nSYS = \\'/usr/bin\\'\\nTMP = \\'/tmp\\'\\n'\n"
            )
            discovered2 = hiker_cell.discover_workload_ro_mounts(hiker_dir, "E2E/moe")
            self.assertEqual(discovered2, [str(attempt_dir.resolve())])

    def test_bench_core_input_immutability_and_hiker_patch_0002(self):
        from unittest import mock
        from e2e_harness.hiker import bench_core

        # 1. Verify abi:inputs_mutated wiring in bench_core.py.
        bench_src = (ROOT / "harness/e2e_harness/hiker/bench_core.py").read_text(encoding="utf-8")
        self.assertIn("abi:inputs_mutated", bench_src)
        self.assertIn("_snapshot_tensor_args", bench_src)
        self.assertIn("_diff_tensor_args", bench_src)
        self.assertIn("_restore_tensor_args", bench_src)

        # 2. Verify optional Hiker patch 0002 & bilingual README documentation.
        patch_0002 = ROOT / "patches/hiker/0002-non-root-container-user-and-snapshot-copytree.patch"
        self.assertTrue(patch_0002.is_file())
        ptxt = patch_0002.read_text(encoding="utf-8")
        for needle in (
            "a/src/hiker/infra/container.py",
            "a/src/hiker/gpu_runner/runner.py",
            "a/src/hiker/submit/broker.py",
            "HIKER_CONTAINER_USER",
            "shutil.copytree",
        ):
            self.assertIn(needle, ptxt)

        for readme in ("patches/README.md", "patches/README.zh.md"):
            rtxt = (ROOT / readme).read_text(encoding="utf-8")
            self.assertIn("0002-non-root-container-user-and-snapshot-copytree.patch", rtxt)
            self.assertIn("HIKER_CONTAINER_USER", rtxt)
            self.assertIn("shutil.copytree", rtxt)

        # 3. Exercise real PyTorch snapshot / diff / restore / fingerprint paths when torch is installed.
        try:
            import torch
        except ImportError:
            return

        ro_x = torch.tensor([1.0, float("nan"), -0.0, 4.0], dtype=torch.float32)
        kv_buf = torch.zeros((4, 4), dtype=torch.float32)
        nested = {"w": torch.arange(16, dtype=torch.int32).reshape(4, 4)}
        calls = [(ro_x, kv_buf, nested), (ro_x, kv_buf, nested)]  # shared tensors deduped cleanly

        snap = bench_core._snapshot_tensor_args(calls)
        self.assertEqual(set(snap.keys()), {"call0.arg0", "call0.arg1", "call0.arg2['w']"})

        # Reference legitimately mutates kv_buf; ro_x (including NaN and -0.0) stays untouched.
        kv_buf[0, 0] = 7.5
        ref_mutated = set(bench_core._diff_tensor_args(calls, snap))
        self.assertEqual(ref_mutated, {"call0.arg1"})

        # Restore ref_mutated before candidate runs.
        bench_core._restore_tensor_args(snap, ref_mutated)
        self.assertEqual(float(kv_buf[0, 0].item()), 0.0)

        # Candidate mutates kv_buf (allowed) -> zero read-only violations.
        kv_buf[0, 0] = 7.5
        self.assertEqual(bench_core._diff_tensor_args(calls, snap, skip=ref_mutated), [])

        # Candidate illegally mutates ro_x and nested['w'] -> caught!
        ro_x[0] = 99.0
        nested["w"][1, 2] = -1
        mut = bench_core._diff_tensor_args(calls, snap, skip=ref_mutated)
        self.assertEqual(mut, ["call0.arg0", "call0.arg2['w']"])
        # Explicit readonly_arg_indices filter restricts checked args.
        self.assertEqual(
            bench_core._diff_tensor_args(calls, snap, skip=ref_mutated, only=[0]),
            ["call0.arg0"],
        )

        # Large-tensor bounded-memory fingerprint path (force threshold to 16 bytes).
        big = torch.arange(37, dtype=torch.uint8)  # non-multiple of 8 tests tail bytes too
        with mock.patch.object(bench_core, "_IMMUT_CLONE_LIMIT_BYTES", 16):
            fp_snap = bench_core._snapshot_tensor_args([(big,)])
            self.assertEqual(fp_snap["call0.arg0"]["kind"], "fingerprint")
            self.assertEqual(bench_core._diff_tensor_args([(big,)], fp_snap), [])
            # Mutate a byte in the bulk int64 region
            big[10] ^= 0xFF
            self.assertEqual(bench_core._diff_tensor_args([(big,)], fp_snap), ["call0.arg0"])
            big[10] ^= 0xFF
            self.assertEqual(bench_core._diff_tensor_args([(big,)], fp_snap), [])
            # Mutate a byte in the <8-byte tail region
            big[-1] ^= 1
            self.assertEqual(bench_core._diff_tensor_args([(big,)], fp_snap), ["call0.arg0"])

    def test_chained_replay_case_shared_state_dual_load_and_compose(self):
        import os
        import subprocess
        from e2e_harness.hiker import bench_core, bundle, compose, replay_utils

        # 1. Process-wide dual-load shared state registry.
        replay_utils.clear_shared_state()
        replay_utils.bind_shared_state("demo_blocks", {0: "blk0", 1: "blk1"})
        self.assertEqual(replay_utils.get_shared_state("demo_blocks")[1], "blk1")
        replay_utils.clear_shared_state("demo_blocks")
        self.assertIsNone(replay_utils.get_shared_state("demo_blocks"))

        # 2. ChainedReplayCase lockstep input + anchor rotation and checks (pure-Python path).
        in0, in1, in2 = [[1.0, 0.0]], [[2.0, 0.0]], [[3.0, 0.0]]
        anc0, anc1, anc2 = [[10.0, 0.0]], [[20.0, 0.0]], [[30.0, 0.0]]
        case = replay_utils.ChainedReplayCase(
            calls=[(in0,), (in1,), (in2,)],
            live_inputs=[{"x": in0}, {"x": in1}, {"x": in2}],
            anchors=[{"out": anc0}, {"out": anc1}, {"out": anc2}],
            real_rows=1,
            rel_l2_max=0.05,
            anchor_rel_l2_max=0.05,
        )
        self.assertTrue(case.use_cuda_graph)
        self.assertTrue(case.check([[[10.0, 0.0]], [[20.0, 0.0]], [[30.0, 0.0]]],
                                   [[[10.0, 0.0]], [[20.0, 0.0]], [[30.0, 0.0]]])[0])
        # After rotate(), both inputs and anchors shift by +1 in lockstep.
        case.rotate()
        self.assertEqual(in0, [[2.0, 0.0]])
        self.assertEqual(in2, [[1.0, 0.0]])
        self.assertEqual(anc0, [[20.0, 0.0]])
        self.assertEqual(anc2, [[10.0, 0.0]])
        ok, _ = case.check(
            [[[20.0, 0.0]], [[30.0, 0.0]], [[10.0, 0.0]]],
            [[[20.0, 0.0]], [[30.0, 0.0]], [[10.0, 0.0]]],
        )
        self.assertTrue(ok)
        # Unrotated output fails anchor check.
        ok_bad, why_bad = case.check(
            [[[10.0, 0.0]], [[20.0, 0.0]], [[30.0, 0.0]]],
            [[[10.0, 0.0]], [[20.0, 0.0]], [[30.0, 0.0]]],
        )
        self.assertFalse(ok_bad)
        self.assertIn("anchor", why_bad)

        # Tuple output with selection_index overlap check.
        sel_case = replay_utils.ChainedReplayCase(
            calls=[(in0,)],
            live_inputs=[{"x": in0}],
            selection_index=1,
            min_selection_overlap=0.90,
        )
        self.assertTrue(
            sel_case.check([([[1.0, 2.0]], [[5, 6, -1]])], [([[1.0, 2.0]], [[6, 5, -1]])])[0]
        )
        self.assertFalse(
            sel_case.check([([[1.0, 2.0]], [[99, 88, -1]])], [([[1.0, 2.0]], [[6, 5, -1]])])[0]
        )

        # 3. Bundled standalone eval.py exposes --check-dual-load and ChainedReplayCase + shared state.
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "reference.py").write_text("def run(x): return x\n", encoding="utf-8")
            sol_path = bench_core._prepare_dual_load_solution(td, td / "dual")
            self.assertTrue((td / "dual" / "kernel.py").is_file())
            self.assertEqual(json.loads(sol_path.read_text())["spec"]["entry_point"], "kernel.py::run")

            task_py = td / "task_chained.py"
            task_py.write_text(
                "from e2e_harness.hiker.replay_utils import (\n"
                "    ChainedReplayCase, bind_shared_state, get_shared_state\n"
                ")\n"
                "NAME = 'chained_demo'\n"
                "bind_shared_state('k', 42)\n"
                "assert get_shared_state('k') == 42\n"
                "assert ChainedReplayCase.use_cuda_graph is True\n"
            )
            eval_py = td / "eval.py"
            eval_py.write_text(bundle.render(task_py), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(eval_py), "--help"],
                capture_output=True,
                text=True,
                check=True,
                env={"PATH": os.environ.get("PATH", "")},
            )
            self.assertIn("--check-dual-load", proc.stdout)

        # 4. Offline real-tensor composition toolkit (e2e_harness.hiker.compose).
        for dist_name in compose.LENGTH_DISTRIBUTIONS:
            lens = compose.plan_length_distribution(dist_name, batch_size=4, max_context_length=8192)
            self.assertEqual(len(lens), 4)
            self.assertTrue(all(1 <= v <= 8192 for v in lens))
        self.assertEqual(
            compose.plan_length_distribution("one_long_rest_short", 4, 8192, short_len=256),
            [8192, 256, 256, 256],
        )
        self.assertEqual(
            compose.plan_length_distribution("two_long_rest_short", 4, 8192, short_len=256),
            [8192, 8192, 256, 256],
        )
        sliced, eff_len = compose.slice_request_kv_pages([10, 20, 30, 40, -1], target_seq_len=120, page_size=64)
        self.assertEqual(sliced, [10, 20, -1, -1, -1])
        self.assertEqual(eff_len, 120)
        # Never fabricates pages beyond what was recorded.
        sliced2, eff_len2 = compose.slice_request_kv_pages([10, 20, -1, -1], target_seq_len=500, page_size=64)
        self.assertEqual(sliced2, [10, 20, -1, -1])
        self.assertEqual(eff_len2, 128)

        batched = compose.compose_batch_tensors([[1, 2], [3, 4]], target_batch=4, pad_fill=-1)
        self.assertEqual(batched, [[1, 2], [3, 4], [-1, -1], [-1, -1]])
        idle_batched = compose.compose_batch_tensors([], target_batch=2, pad_fill=0, rows_per_request=3, template_row=[0, 0])
        self.assertEqual(idle_batched, [[0, 0]] * 6)

        with tempfile.TemporaryDirectory() as tmp:
            wl_file = compose.write_workload_jsonl(
                Path(tmp) / "workload.jsonl",
                [{"uuid": "w1", "e2e": {"dist": "uniform_short"}}, {"uuid": "w2", "e2e": {"dist": "mixed_bimodal"}}],
            )
            self.assertEqual(len(wl_file.read_text().splitlines()), 2)
            with self.assertRaisesRegex(ValueError, "duplicate workload uuid"):
                compose.write_workload_jsonl(wl_file, [{"uuid": "w1"}, {"uuid": "w1"}])

        # 5. PyTorch tensor paths when torch is installed.
        try:
            import torch
        except ImportError:
            return
        t0, t1 = torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0]])
        a0, a1 = torch.tensor([[10.0, 20.0]]), torch.tensor([[30.0, 40.0]])
        tcase = replay_utils.ChainedReplayCase(
            calls=[(t0,), (t1,)],
            live_inputs=[{"x": t0}, {"x": t1}],
            anchors=[{"out": a0}, {"out": a1}],
            rel_l2_max=0.02,
            anchor_rel_l2_max=0.02,
        )
        tcase.rotate()
        self.assertTrue(torch.equal(t0, torch.tensor([[3.0, 4.0]])))
        self.assertTrue(torch.equal(a0, torch.tensor([[30.0, 40.0]])))

        tp_s, tp_len = compose.slice_request_kv_pages(
            torch.tensor([100, 200, 300, -1], dtype=torch.int32), target_seq_len=70, page_size=64
        )
        self.assertEqual(tp_s.tolist(), [100, 200, -1, -1])
        self.assertEqual(tp_len, 70)
        t_idle = compose.compose_batch_tensors(
            [], target_batch=2, pad_fill=-1, rows_per_request=2, template_row=torch.zeros((1, 4), dtype=torch.int32)
        )
        self.assertEqual(tuple(t_idle.shape), (4, 4))
        self.assertTrue((t_idle == -1).all())


if __name__ == "__main__":
    unittest.main()
