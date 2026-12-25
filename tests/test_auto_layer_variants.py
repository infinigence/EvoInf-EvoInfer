"""Tests for automatic heterogeneous decoder layer variant discovery (`layer_plan`),
structural signature validation, baseline `layer_variant_shares` pruning, and targeted
per-variant block seed mounting."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness import config, display, evidence, mock
from e2e_harness.blocks import (
    effective_layer_variant_ids,
    select_layer_variants,
    tuning_capabilities,
    validate_layer_plan,
    validate_layer_variant_shares,
)
from e2e_harness.engine import Controller


def _sample_block_plan():
    return {
        "schema_version": 1,
        "blocks": [
            {
                "id": "kda",
                "operations": ["model:KDA.forward"],
                "engine_binding": {"symbol": "KDA.forward", "call": "forward(x)"},
                "supported": True,
                "reason": "KDA linear attention",
                "source_refs": ["model.py:KDA"],
                "gpus": 1,
                "task_ids": ["task_kda"],
            },
            {
                "id": "mla",
                "operations": ["model:MLA.forward"],
                "engine_binding": {"symbol": "MLA.forward", "call": "forward(x)"},
                "supported": True,
                "reason": "MLA full attention",
                "source_refs": ["model.py:MLA"],
                "gpus": 1,
                "task_ids": ["task_mla"],
            },
            {
                "id": "moe",
                "operations": ["model:MoE.forward"],
                "engine_binding": {"symbol": "MoE.forward", "call": "forward(x)"},
                "supported": True,
                "reason": "Sparse MXFP4 MoE",
                "source_refs": ["model.py:MoE"],
                "gpus": 1,
                "task_ids": ["task_moe"],
            },
            {
                "id": "mlp",
                "operations": ["model:MLP.forward"],
                "engine_binding": {"symbol": "MLP.forward", "call": "forward(x)"},
                "supported": True,
                "reason": "Dense MLP layer 0",
                "source_refs": ["model.py:MLP"],
                "gpus": 1,
                "task_ids": ["task_mlp"],
            },
        ],
    }


def _sample_layer_plan(world_size=4):
    mla_idx = [3 + 4 * i for i in range(23)] + [92]  # 24 layers
    mlp_idx = [0]
    used = set(mla_idx) | set(mlp_idx)
    kda_idx = [i for i in range(93) if i not in used]  # 68 layers
    return {
        "schema_version": 1,
        "total_layers": 93,
        "variants": [
            {
                "id": "kda_moe",
                "layer_indices": kda_idx,
                "layer_count": len(kda_idx),
                "blocks": ["kda", "moe"],
                "collectives": ["attn_tp_ar", "moe_tp_ep_ar"],
                "special_flags": ["writes_block on layer % 12 == 0"],
                "instructions": "Optimize KDA+MoE decoder layers including periodic block-12 AttnRes writes.",
                "supported": True,
                "reason": "68 KDA linear-attention + MXFP4 MoE layers",
                "source_refs": ["model.py:KimiK3DecoderLayer"],
                "gpus": world_size,
                "task_ids": ["task_layer_kda_moe"],
            },
            {
                "id": "mla_moe",
                "layer_indices": mla_idx,
                "layer_count": len(mla_idx),
                "blocks": ["mla", "moe"],
                "collectives": ["dcp_a2a", "attn_tp_ar", "moe_tp_ep_ar"],
                "instructions": "Optimize MLA+MoE decoder layers with DCP8 FP8 KV and MNNVL collectives.",
                "supported": True,
                "reason": "24 MLA full-attention + MXFP4 MoE layers",
                "source_refs": ["model.py:KimiK3DecoderLayer"],
                "gpus": world_size,
                "task_ids": ["task_layer_mla_moe"],
            },
            {
                "id": "kda_mlp",
                "layer_indices": mlp_idx,
                "layer_count": 1,
                "blocks": ["kda", "mlp"],
                "collectives": ["attn_tp_ar", "mlp_tp_ar"],
                "supported": True,
                "reason": "Single dense layer 0 (KDA + dense MLP)",
                "source_refs": ["model.py:KimiK3DecoderLayer"],
                "gpus": world_size,
                "task_ids": ["task_layer_kda_mlp"],
            },
        ],
    }


def _fake_request(world_size=4, max_layer_variants=4):
    return {
        "config": {
            "decomposition": {"max_blocks": 8, "max_layer_variants": max_layer_variants},
            "selection": {
                "min_e2e_share": 0.05,
                "max_blocks": 4,
                "min_layer_variant_share": 0.05,
                "max_layer_variants": max_layer_variants,
            },
        },
        "parallel": {"name": "tp4", "world_size": world_size, "layer_variants": [], "routes": []},
    }


class LayerPlanValidationTests(unittest.TestCase):
    def test_valid_heterogeneous_layer_plan_passes(self):
        bp = _sample_block_plan()
        lp = _sample_layer_plan()
        req = _fake_request()
        validate_layer_plan(lp, bp, req)
        self.assertEqual(
            effective_layer_variant_ids(req["parallel"], {"layer_plan": lp}),
            ("kda_moe", "mla_moe", "kda_mlp"),
        )

    def test_rejects_duplicate_structural_signature(self):
        bp = _sample_block_plan()
        lp = _sample_layer_plan()
        # Split kda_moe into two variants with identical (blocks, collectives) -> must fail!
        kda_v = lp["variants"][0]
        half = len(kda_v["layer_indices"]) // 2
        dup_v = {
            **kda_v,
            "id": "kda_moe_write",
            "layer_indices": kda_v["layer_indices"][half:],
            "layer_count": len(kda_v["layer_indices"]) - half,
            "task_ids": ["task_layer_kda_moe_write"],
        }
        kda_v["layer_indices"] = kda_v["layer_indices"][:half]
        kda_v["layer_count"] = half
        lp["variants"].append(dup_v)
        with self.assertRaisesRegex(ValueError, "identical structural signature"):
            validate_layer_plan(lp, bp, _fake_request())

    def test_rejects_omitted_supported_block(self):
        bp = _sample_block_plan()
        lp = _sample_layer_plan()
        # Drop mla_moe and re-index remaining layers cleanly -> mla block from block_plan is uncovered!
        kda_v = {**lp["variants"][0], "layer_indices": list(range(1, 69)), "layer_count": 68}
        mlp_v = {**lp["variants"][2], "layer_indices": [0], "layer_count": 1}
        lp["variants"] = [kda_v, mlp_v]
        lp["total_layers"] = 69
        with self.assertRaisesRegex(ValueError, "omits supported block"):
            validate_layer_plan(lp, bp, _fake_request())

    def test_rejects_overlapping_layer_indices_and_total_mismatch(self):
        bp = _sample_block_plan()
        lp = _sample_layer_plan()
        lp["variants"][1]["layer_indices"][0] = lp["variants"][0]["layer_indices"][0]
        with self.assertRaisesRegex(ValueError, "overlaps layer_indices"):
            validate_layer_plan(lp, bp, _fake_request())

        lp2 = _sample_layer_plan()
        lp2["total_layers"] = 100
        with self.assertRaisesRegex(ValueError, "layer_count sum"):
            validate_layer_plan(lp2, bp, _fake_request())

    def test_single_variant_layer_plan_stays_single_layer_stage(self):
        bp = {
            "schema_version": 1,
            "blocks": [b for b in _sample_block_plan()["blocks"] if b["id"] in ("kda", "moe")],
        }
        lp = {
            "schema_version": 1,
            "total_layers": 32,
            "variants": [
                {
                    "id": "uniform",
                    "layer_count": 32,
                    "blocks": ["kda", "moe"],
                    "collectives": ["attn_tp_ar", "moe_tp_ep_ar"],
                    "supported": True,
                    "reason": "All 32 layers homogeneous",
                    "source_refs": ["model.py:Layer"],
                    "gpus": 4,
                    "task_ids": ["task_layer"],
                }
            ],
        }
        req = _fake_request()
        validate_layer_plan(lp, bp, req)
        # Single variant stays on the default `layer` stage (no split).
        self.assertEqual(effective_layer_variant_ids(req["parallel"], {"layer_plan": lp}), ())

    def test_layer_variant_shares_validation_and_pruning(self):
        lp = _sample_layer_plan()
        shares = {"kda_moe": 0.56, "mla_moe": 0.24, "kda_mlp": 0.004}
        validate_layer_variant_shares(shares, lp)

        with self.assertRaisesRegex(ValueError, "missing"):
            validate_layer_variant_shares({"kda_moe": 0.56}, lp)

        caps = select_layer_variants(lp["variants"], shares, min_share=0.05, max_tuned=4)
        self.assertTrue(caps["layer:kda_moe"]["supported"])
        self.assertTrue(caps["layer:mla_moe"]["supported"])
        self.assertFalse(caps["layer:kda_mlp"]["supported"])
        self.assertIn("below selection threshold", caps["layer:kda_mlp"]["reason"])

        # Static parallel.layer_variants takes precedence over discovered layer_plan.
        static_layout = {"layer_variants": [{"id": "custom_v"}]}
        self.assertEqual(
            effective_layer_variant_ids(static_layout, {"layer_plan": lp}),
            ("custom_v",),
        )
        disc = {
            "capabilities": {"layer:custom_v": {"supported": True}},
            "block_plan": _sample_block_plan(),
            "layer_plan": lp,
        }
        base = {
            "block_shares": {"kda": 0.16, "mla": 0.07, "moe": 0.55, "mlp": 0.002},
            "layer_variant_shares": shares,
        }
        out_caps = tuning_capabilities(disc, _fake_request()["config"], base, layout=static_layout)
        self.assertIn("layer:custom_v", out_caps)
        self.assertNotIn("layer:kda_moe", out_caps)


class AutoLayerVariantsControllerTests(unittest.TestCase):
    def test_end_to_end_auto_discovered_heterogeneous_layers_and_targeted_seeds(self):
        cfg = mock.demo_config()
        cfg["parallel"] = [
            {
                "name": "tp4",
                "world_size": 4,
                "tp": 4,
                "dp": 1,
                "rank_mapping": "4-rank TP group",
                "speculation": "draft_a",
                "routes": [],
            }
        ]
        cfg["simulate_retry"] = False
        cfg["budget"]["rounds"] = 1
        cfg["simulate_auto_layer_plan"] = {
            "blocks": {
                "kda": ("KimiK3DeltaAttention.forward", 0.16),
                "mla": ("KimiK3MLAAttention.forward", 0.07),
                "moe": ("KimiK3MoE.forward", 0.55),
                "mlp": ("KimiK3MLP.forward", 0.002),
            },
            "layer_plan": _sample_layer_plan(world_size=4),
            "layer_variant_shares": {
                "kda_moe": 0.56,
                "mla_moe": 0.24,
                "kda_mlp": 0.004,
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

            # Blocks: kda, mla, moe pass; mlp (<5%) skipped.
            self.assertEqual(jobs["tp4.r1.block.kda"]["state"], "passed")
            self.assertEqual(jobs["tp4.r1.block.mla"]["state"], "passed")
            self.assertEqual(jobs["tp4.r1.block.moe"]["state"], "passed")
            self.assertEqual(jobs["tp4.r1.block.mlp"]["state"], "skipped")

            # Auto-discovered layer variants: kda_moe and mla_moe ran independently; kda_mlp (<5%) skipped!
            self.assertEqual(jobs["tp4.r1.layer.kda_moe"]["state"], "passed")
            self.assertEqual(jobs["tp4.r1.layer.mla_moe"]["state"], "passed")
            self.assertEqual(jobs["tp4.r1.layer.kda_mlp"]["state"], "skipped")
            self.assertNotIn("tp4.r1.layer", jobs)

            # Capture froze separate task contracts only for supported blocks and selected layer variants.
            cap_res = json.loads(Path(jobs["tp4.r0.capture"]["result_path"]).read_text())
            self.assertEqual(
                set(cap_res["task_contracts"].keys()),
                {"block:kda", "block:mla", "block:moe", "layer:kda_moe", "layer:mla_moe"},
            )

            # Targeted block seed filtering:
            # - kda_moe receives ONLY block-kda + block-moe (NOT block-mla)
            # - mla_moe receives ONLY block-mla + block-moe (NOT block-kda)
            kda_req = json.loads(
                (run_dir / "jobs/tp4.r1.layer.kda_moe/attempt-1/request.json").read_text()
            )
            mla_req = json.loads(
                (run_dir / "jobs/tp4.r1.layer.mla_moe/attempt-1/request.json").read_text()
            )
            self.assertEqual({s["name"] for s in kda_req["seeds"]}, {"block-kda", "block-moe"})
            self.assertEqual({s["name"] for s in mla_req["seeds"]}, {"block-mla", "block-moe"})

            # Variant prompt carries its blocks, collectives, and special_flags.
            kda_prompt = (run_dir / "jobs/tp4.r1.layer.kda_moe/attempt-1/prompt.md").read_text()
            self.assertIn("writes_block on layer % 12 == 0", kda_prompt)
            self.assertIn("blocks=kda, moe", kda_prompt)

            # Integrate, round, and e2e all completed cleanly.
            self.assertEqual(jobs["tp4.r1.integrate"]["state"], "passed")
            self.assertEqual(jobs["tp4.r1.round"]["state"], "passed")
            self.assertEqual(jobs["tp4.r1.e2e"]["state"], "passed")

            # Discover display summary lists the discovered layer variants.
            _, summary = display.summarize_job(
                {"id": "tp4.r0.discover", "stage": "discover"}, jobs["tp4.r0.discover"]
            )
            self.assertIn("layers: kda_moe, mla_moe, kda_mlp", summary)

    def test_baseline_missing_layer_variant_shares_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            lp = _sample_layer_plan(world_size=4)
            req = _fake_request(world_size=4)
            req.update(
                run_id="r1",
                job_id="tp4.r0.baseline",
                attempt_id="a1",
                config_id="c1",
                stage="baseline",
                simulate=True,
                block_plan=_sample_block_plan(),
                layer_plan=lp,
                deployment_contract={"model": "m"},
                matrix=[{"id": "c1"}],
            )
            req["config"]["gates"] = {"repeats": 1, "contract_mode": "strict"}
            raw = td / "raw.json"
            raw.write_text("{}")
            se = td / "se.json"
            se.write_text("{}")
            ref = lambda p: {"path": str(p), "sha256": evidence.file_hash(p)}
            res = {
                "run_id": "r1",
                "job_id": "tp4.r0.baseline",
                "attempt_id": "a1",
                "config_id": "c1",
                "status": "ok",
                "simulated": True,
                "artifacts": [ref(raw)],
                "block_shares": {"kda": 0.16, "mla": 0.07, "moe": 0.55, "mlp": 0.002},
                "share_evidence": ref(se),
                "measurements": [],
            }
            with self.assertRaisesRegex(ValueError, "baseline layer_variant_shares"):
                evidence.validate_result(res, req, td)


if __name__ == "__main__":
    unittest.main()
