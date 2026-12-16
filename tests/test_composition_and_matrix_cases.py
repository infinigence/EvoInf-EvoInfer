import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from e2e_harness import accept, config, perf_pool


class CompositionAndMatrixCasesTest(unittest.TestCase):
    def test_perf_pool_composition_need_and_plan(self):
        rows = []
        for b, lo, hi, n in [("ctx1k", 900, 1300, 30), ("ctx100k", 95000, 105000, 10)]:
            for i in range(n):
                rows.append({
                    "id": f"{b}-{i:03d}",
                    "bucket": b,
                    "prompt_tokens": (lo + hi) // 2,
                    "messages": [{"role": "user", "content": f"prompt {b} {i}"}],
                })
        entries = [
            accept.MatrixEntry("bs8-onelong", 8, None, (("ctx100k", 1), ("ctx1k", 7))),
            accept.MatrixEntry("bs4-eq1k", 4, "ctx1k"),
        ]
        need = perf_pool.per_session_need(entries, warmup_waves=1, waves=2)
        self.assertEqual(need["ctx100k"], 3)
        self.assertEqual(need["ctx1k"], 21 + 12)
        # Need 33 ctx1k; add 5 more so plan succeeds
        for i in range(30, 35):
            rows.append({
                "id": f"ctx1k-{i:03d}",
                "bucket": "ctx1k",
                "prompt_tokens": 1100,
                "messages": [{"role": "user", "content": f"prompt ctx1k {i}"}],
            })
        sched = perf_pool.plan(rows, entries, warmup_waves=1, waves=2)
        waves = sched["A1"]["bs8-onelong"]
        self.assertEqual(len(waves), 3)
        for w in waves:
            self.assertEqual(len(w), 8)
            self.assertEqual(sum(1 for r in w if r["bucket"] == "ctx100k"), 1)
            self.assertEqual(sum(1 for r in w if r["bucket"] == "ctx1k"), 7)
        seen_ids = [r["id"] for w in sched["A1"]["bs8-onelong"] + sched["A1"]["bs4-eq1k"] for r in w]
        self.assertEqual(len(seen_ids), len(set(seen_ids)))

    def test_config_matrix_cases_non_cartesian(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "AGENTS.md").write_text("# agents\n")
            cfg_path = td / "campaign.json"
            cfg = {
                "cell": {"agents_template": str(td / "AGENTS.md")},
                "model": {"repo": str(td), "weights": "/weights"},
                "optimizer": {"kind": "generic", "platforms": ["nvidia"], "repo": str(td)},
                "batch_sizes": [8, 48],
                "batch_scope": "global_requests",
                "parallel": [{"name": "tp8ep2", "world_size": 8, "tp": 8, "ep": 2, "dp": 1, "speculation": "auto", "rank_mapping": "TP8 spans 0..7; EP2 overlaps"}],
                "gpu_pool": {"ids": list(range(8))},
                "lengths": [
                    {"name": "eq1k", "distribution": "uniform", "input_tokens": [900, 1300], "output_tokens": 512},
                    {"name": "onelong", "distribution": "mixed", "input_tokens": [900, 105000], "output_tokens": 512},
                ],
                "matrix_cases": [
                    {"id": "bs8-eq1k", "batch_size": 8, "length": "eq1k", "bucket": "ctx1k"},
                    {"id": "bs48-onelong", "batch_size": 48, "length": "onelong",
                     "composition": {"ctx100k": 1, "ctx1k": 47}},
                ],
                "agent": {"argv": ["echo", "{prompt}"]},
            }
            cfg_path.write_text(json.dumps(cfg))
            loaded = config.load_config(cfg_path)
            mat = config.matrix(loaded, loaded["parallel"][0])
            self.assertEqual([m["id"] for m in mat], ["bs8-eq1k", "bs48-onelong"])
            self.assertEqual(mat[1]["composition"], {"ctx100k": 1, "ctx1k": 47})

    def test_request_entries_accepts_per_dp_rank_global_batch(self):
        from types import SimpleNamespace

        site = SimpleNamespace(
            matrix=(
                accept.MatrixEntry(id="bs1-short", batch=4, bucket="short"),
                accept.MatrixEntry(id="bs8-mixed", batch=32, bucket="short", composition=(("long", 4), ("short", 28))),
            )
        )
        req = {
            "matrix": [
                {"id": "bs1-short", "batch_size": 1, "batch_scope": "per_dp_rank", "parallel": {"dp": 4}},
                {"id": "bs8-mixed", "batch_size": 8, "batch_scope": "per_dp_rank", "parallel": {"dp": 4}},
            ]
        }
        matched = accept.request_entries(site, req)
        self.assertEqual([e.id for e in matched], ["bs1-short", "bs8-mixed"])
        self.assertEqual([e.batch for e in matched], [4, 32])

        # global_requests must still reject mismatched batch sizes.
        bad_req = {
            "matrix": [{"id": "bs1-short", "batch_size": 1, "batch_scope": "global_requests", "parallel": {"dp": 4}}]
        }
        with self.assertRaises(SystemExit):
            accept.request_entries(site, bad_req)


if __name__ == "__main__":
    unittest.main()
