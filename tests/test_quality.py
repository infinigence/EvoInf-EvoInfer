"""Quality probe: case lint, slot assignment, blind pairing, judge protocol, verdict rule."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import random
import sys
import tempfile
import textwrap
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from e2e_harness import quality as q  # noqa: E402
from fakes import FAKE_JUDGE  # noqa: E402

EN_CHOICE = textwrap.dedent("""\
    A beam of unpolarized light passes through two ideal linear polarizers. The transmission axis
    of the second polarizer is rotated by 60 degrees relative to the first. Absorption in the
    glass is negligible, and the beam strikes both polarizers at normal incidence.
    What fraction of the incident intensity leaves the second polarizer?

    A. 1/2
    B. 1/4
    C. 1/8
    D. 3/8

    Reason it through, then finish with a final line of the form 'ANSWER: <letter>'.
    """)

ZH_PASSAGE = textwrap.dedent("""\
    却说宝玉自那日在园中闲步，偶然走到沁芳闸边，见一株桃花开得正盛，落红成阵，便携了一套书，坐在
    石上细看。正看到得意处，一阵风过，把树上桃花吹下一大半来，落得满身满书满地皆是。宝玉要抖将下来，
    恐怕脚步践踏了，只得兜了那花瓣，来至池边，抖在池内。那花瓣浮在水面，飘飘荡荡，竟流出沁芳闸去了。
    回来只见地下还有许多，宝玉正踟蹰间，只听背后有人说道：“你在这里做什么？”宝玉一回头，却是林黛玉来了，
    肩上担着花锄，锄上挂着花囊，手内拿着花帚。黛玉说撂在水里不好，不如扫了装在绢袋里，埋在土里，
    日久随土化了，岂不干净。

    请根据上文回答：宝玉把落在身上的花瓣怎样处置？黛玉又主张怎样处置？
    """)

EN_OPEN = textwrap.dedent("""\
    The harbour town woke slowly that winter. Fishing boats sat on the shingle with their nets
    folded, and the only sound before dawn was the baker dragging sacks of flour across the yard.
    Maren, who kept the lighthouse at the end of the mole, had not spoken to anyone in eleven days,
    and she meant to keep it that way until the supply boat came back from the mainland.

    Continue the story for a few paragraphs, keeping Maren and the setting consistent.
    """)

FOX = ("The quick brown fox jumps over the lazy dog while the engineer profiles the kernel. " * 60)


def row(id, category, content, expected, bucket="short", lang="en", tokens=500):
    return {
        "id": id, "bucket": bucket, "category": category, "lang": lang, "source": "test",
        "messages": [{"role": "user", "content": content}], "input_tokens": tokens,
        "expected": expected,
    }


def good_rows():
    return [
        row("en-choice", "qa_choice", EN_CHOICE, {"type": "choice", "answer": "C"}),
        row("zh-passage", "passage_qa", ZH_PASSAGE, {"type": "key_facts", "facts": [
            {"fact": "宝玉把花瓣抖在池内", "evidence": "抖在池内"},
            {"fact": "黛玉主张扫了埋在土里", "evidence": "埋在土里"},
        ]}, lang="zh"),
        row("en-open", "open_gen", EN_OPEN, {"type": "rubric", "rubric": "stay with Maren"}),
    ]


def lock_for(data, **over):
    lock = {
        "cases_sha256": hashlib.sha256(data).hexdigest(),
        "n": {"short": 3},
        "buckets": {"short": {"min": 100, "max": 1000}},
        "chat_template_kwargs": {"thinking": False},
        "probe": {"max_tokens": 1024, "temperature": 0, "concurrency": 32},
    }
    lock.update(over)
    return lock


def lint(rows, **lock_over):
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    with tempfile.TemporaryDirectory() as tmp:
        cases, lock = Path(tmp, "cases.jsonl"), Path(tmp, "cases.lock.json")
        cases.write_bytes(data)
        lock.write_text(json.dumps(lock_for(data, **lock_over)))
        return q.lint_cases(*q.load_cases(cases, lock))


def has(problems, needle):
    return any(needle in p for p in problems)


class LintTests(unittest.TestCase):
    def test_natural_zh_and_en_cases_pass(self):
        self.assertEqual(lint(good_rows()), [])

    def test_fox_prompt_fails_information_rule(self):
        rows = good_rows()
        rows[2]["messages"][0]["content"] = FOX
        problems = lint(rows)
        self.assertTrue(has(problems, "en-open: low-information prompt"), problems)

    def test_line_repeated_four_times_fails(self):
        rows = good_rows()
        rows[2]["messages"][0]["content"] = EN_OPEN + "\nKeep going.\n" * 4
        self.assertTrue(has(lint(rows), "line repeated more than 3 times"))

    def test_evidence_must_be_verbatim(self):
        rows = good_rows()
        rows[1]["expected"]["facts"][0]["evidence"] = "抖在湖内"
        self.assertTrue(has(lint(rows), "zh-passage: fact 0 evidence is not a verbatim substring"))

    def test_bucket_token_range(self):
        rows = good_rows()
        rows[0]["input_tokens"] = 1001
        self.assertTrue(has(lint(rows), "en-choice: input_tokens 1001 outside bucket short"))

    def test_category_fixes_expected_type(self):
        rows = good_rows()
        rows[0]["expected"] = {"type": "rubric", "rubric": "x"}
        self.assertTrue(has(lint(rows), "qa_choice requires expected.type choice"))

    def test_choice_needs_options_and_answer_instruction(self):
        rows = good_rows()
        rows[0]["messages"][0]["content"] = EN_CHOICE.replace("D. 3/8", "D) 3/8").replace("ANSWER:", "")
        problems = lint(rows)
        self.assertTrue(has(problems, "option line 'D. '"), problems)
        self.assertTrue(has(problems, "ANSWER: <letter>"), problems)

    def test_ids_prompts_counts_and_hash(self):
        rows = good_rows()
        rows[2] = dict(rows[1])
        problems = lint(rows)
        self.assertTrue(has(problems, "zh-passage: duplicate id"))
        self.assertTrue(has(problems, "duplicate prompts"))
        self.assertTrue(has(lint(good_rows()[:2]), "bucket short: 2 cases != lock n 3"))
        self.assertTrue(has(lint(good_rows(), cases_sha256="0" * 64), "!= lock"))


def load_builder():
    path = ROOT / "datasets" / "semantic-v1" / "build_cases.py"
    spec = importlib.util.spec_from_file_location("build_cases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BuilderValidationTests(unittest.TestCase):
    TARGET = {("short", "qa_choice"): 1, ("short", "passage_qa"): 1, ("short", "open_gen"): 1}

    def _problems(self, rows):
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        return load_builder().set_problems(rows, lock_for(data), self.TARGET)

    def test_a_lint_clean_set_with_the_build_counts_is_accepted(self):
        self.assertEqual(self._problems(good_rows()), [])

    def test_rows_lint_refuses_are_refused(self):
        rows = good_rows()
        rows[0]["lang"] = "fr"
        rows[0]["messages"][0]["content"] = EN_CHOICE.replace("ANSWER:", "FINAL:")
        self.assertEqual(self._problems(rows), [
            "en-choice: lang must be en or zh",
            "en-choice: prompt must instruct a final line 'ANSWER: <letter>'",
        ])

    def test_category_counts_must_match_build_json(self):
        rows = good_rows()
        rows[2] = dict(rows[2], category="passage_qa", expected=rows[1]["expected"],
                       messages=[{"role": "user", "content": ZH_PASSAGE + "\n再说一遍。"}])
        self.assertTrue(has(self._problems(rows), "counts {"))

    def _gpqa_fixture(self, tmp: Path, n: int = 2):
        recs = []
        ids = []
        for i in range(n):
            rid = f"rec{i:04d}"
            ids.append(rid)
            recs.append({
                "Record ID": rid,
                "High-level domain": "Physics",
                "Subdomain": "Optics",
                "Question": f"Sample physics problem {i}: compute the exact polarization transmission.",
                "Correct Answer": f"Correct result {i}",
                "Incorrect Answer 1": f"Wrong A {i}",
                "Incorrect Answer 2": f"Wrong B {i}",
                "Incorrect Answer 3": f"Wrong C {i}",
            })
        gpqa_path = tmp / "gpqa.jsonl"
        gpqa_path.write_text("".join(json.dumps(r) + "\n" for r in recs))
        ids_path = tmp / "gpqa_ids.txt"
        ids_path.write_text("".join(f"{r}\n" for r in ids))
        cfg = {
            "buckets": {"short": {"min": 400, "max": 1600}, "mixed": {"min": 7000, "max": 9400}},
            "counts": {"short": {"qa_choice": n}},
            "probe": {"max_tokens": 1024, "temperature": 0, "concurrency": 32},
            "gpqa_bucket": "short",
            "target": {("short", "qa_choice"): n},
        }
        return cfg, gpqa_path, ids_path

    def test_build_case_set_defaults_to_gpqa_only(self):
        builder = load_builder()
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cfg, gpqa_path, ids_path = self._gpqa_fixture(t, n=2)
            cases, lock, data, problems = builder.build_case_set(
                cfg=cfg,
                gpqa_path=gpqa_path,
                gpqa_ids_path=ids_path,
                tokenizer_label="/fake/tok",
                chat_template_kwargs={},
                token_counter=lambda c: 600,
                built_at="2026-12-14",
            )
            self.assertEqual(problems, [])
            self.assertEqual(len(cases), 2)
            self.assertEqual(lock["n"], {"short": 2})
            self.assertEqual(set(lock["buckets"]), {"short"})
            self.assertEqual(set(lock["sources"]), {"gpqa"})
            self.assertEqual(hashlib.sha256(data).hexdigest(), lock["cases_sha256"])

    def test_build_case_set_merges_gpqa_and_extra_jsonl(self):
        builder = load_builder()
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cfg, gpqa_path, ids_path = self._gpqa_fixture(t, n=2)
            extra = t / "custom.jsonl"
            extra.write_text(json.dumps({
                "id": "custom-mixed-01",
                "bucket": "mixed",
                "category": "open_gen",
                "lang": "en",
                "source": "custom-corpus",
                "messages": [{"role": "user", "content": EN_OPEN}],
                "expected": {"type": "rubric", "rubric": "stay consistent with Maren"},
            }) + "\n")
            cases, lock, _data, problems = builder.build_case_set(
                cfg=cfg,
                gpqa_path=gpqa_path,
                gpqa_ids_path=ids_path,
                tokenizer_label="/fake/tok",
                chat_template_kwargs={},
                token_counter=lambda c: 600 if c["bucket"] == "short" else 8000,
                built_at="2026-12-14",
                extra_jsonl=[extra],
            )
            self.assertEqual(problems, [])
            self.assertEqual(len(cases), 3)
            self.assertEqual(lock["n"], {"short": 2, "mixed": 1})
            self.assertEqual(set(lock["sources"]), {"gpqa", "extra_jsonl"})

    def test_build_case_set_supports_custom_extra_jsonl_without_gpqa(self):
        builder = load_builder()
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cfg, _gpqa_path, _ids_path = self._gpqa_fixture(t, n=2)
            extra = t / "custom_only.jsonl"
            extra.write_text(json.dumps({
                "id": "custom-only-01",
                "bucket": "mixed",
                "category": "open_gen",
                "lang": "en",
                "source": "custom-corpus",
                "messages": [{"role": "user", "content": EN_OPEN}],
                "expected": {"type": "rubric", "rubric": "stay consistent with Maren"},
            }) + "\n")
            cases, lock, _data, problems = builder.build_case_set(
                cfg=cfg,
                gpqa_path=None,
                gpqa_ids_path=None,
                tokenizer_label="/fake/tok",
                chat_template_kwargs={},
                token_counter=lambda c: 8000,
                built_at="2026-12-14",
                extra_jsonl=[extra],
            )
            self.assertEqual(problems, [])
            self.assertEqual(len(cases), 1)
            self.assertEqual(lock["n"], {"mixed": 1})
            self.assertEqual(set(lock["sources"]), {"extra_jsonl"})

    def test_build_case_set_requires_at_least_one_input_and_valid_buckets(self):
        builder = load_builder()
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cfg, _gpqa_path, _ids_path = self._gpqa_fixture(t, n=1)
            with self.assertRaises(ValueError):
                builder.build_case_set(
                    cfg=cfg,
                    gpqa_path=None,
                    gpqa_ids_path=None,
                    tokenizer_label="/fake/tok",
                    chat_template_kwargs={},
                    token_counter=lambda c: 600,
                    built_at="2026-12-14",
                )
            bad_extra = t / "bad_bucket.jsonl"
            bad_extra.write_text(json.dumps({
                "id": "bad-01",
                "bucket": "ultra",
                "category": "open_gen",
                "lang": "en",
                "source": "custom-corpus",
                "messages": [{"role": "user", "content": EN_OPEN}],
                "expected": {"type": "rubric", "rubric": "stay consistent with Maren"},
            }) + "\n")
            with self.assertRaisesRegex(ValueError, "ultra"):
                builder.build_case_set(
                    cfg=cfg,
                    gpqa_path=None,
                    gpqa_ids_path=None,
                    tokenizer_label="/fake/tok",
                    chat_template_kwargs={},
                    token_counter=lambda c: 600,
                    built_at="2026-12-14",
                    extra_jsonl=[bad_extra],
                )

    def test_load_build_config_accepts_default_build_json(self):
        builder = load_builder()
        cfg = builder.load_build_config(ROOT / "datasets" / "semantic-v1" / "build.json")
        self.assertEqual(cfg["gpqa_bucket"], "short")
        self.assertEqual(cfg["target"], {("short", "qa_choice"): 48})
        self.assertIn("mixed", cfg["buckets"])


class SelectSuiteTests(unittest.TestCase):
    def _cases(self, counts):
        return [row(f"{bucket}-{cat}-{i:02d}", cat, f"{bucket} {cat} {i}", {}, bucket=bucket)
                for (bucket, cat), n in counts.items() for i in range(n)]

    def _tally(self, picked):
        return dict(sorted(Counter((r["bucket"], r["category"]) for r in picked).items()))

    def test_quota_is_proportional_per_bucket(self):
        cases = self._cases({("short", "qa_choice"): 48, ("short", "passage_qa"): 16,
                             ("mixed", "passage_qa"): 48, ("mixed", "open_gen"): 16})
        self.assertEqual(self._tally(q.select_suite(cases, 16)), {
            ("mixed", "open_gen"): 4, ("mixed", "passage_qa"): 12,
            ("short", "passage_qa"): 4, ("short", "qa_choice"): 12})

    def test_largest_remainder_fills_the_last_slot(self):
        cases = self._cases({("short", "qa_choice"): 5, ("short", "passage_qa"): 3,
                             ("short", "open_gen"): 2})
        # shares of 4: 2.0, 1.2, 0.8 -> floors 2, 1, 0; the 0.8 remainder takes the last slot
        self.assertEqual(self._tally(q.select_suite(cases, 4)), {
            ("short", "open_gen"): 1, ("short", "passage_qa"): 1, ("short", "qa_choice"): 2})

    def test_subset_is_hash_order_within_category_and_ignores_file_order(self):
        cases = self._cases({("short", "qa_choice"): 6, ("short", "passage_qa"): 6})
        shuffled = cases[:]
        random.Random(3).shuffle(shuffled)
        got = sorted(r["id"] for r in q.select_suite(shuffled, 4))
        self.assertEqual(got, sorted(r["id"] for r in q.select_suite(cases, 4)))
        qa = sorted((r["id"] for r in cases if r["category"] == "qa_choice"),
                    key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        self.assertEqual([i for i in got if "qa_choice" in i], sorted(qa[:2]))

    def test_all_keeps_every_case_and_oversized_quota_raises(self):
        cases = self._cases({("short", "qa_choice"): 3, ("mixed", "open_gen"): 2})
        self.assertEqual(q.select_suite(cases, "all"), cases)
        with self.assertRaisesRegex(ValueError, "bucket mixed has 2 cases, suite needs 3"):
            q.select_suite(cases, 3)


def outputs_for(cases, text=lambda arm, case: "same text " + case["id"], finish="stop"):
    return {arm: {c["id"]: {"content": text(arm, c), "reasoning": "", "finish_reason": finish,
                            "prompt_tokens": 1} for c in cases} for arm in q.ARMS}


class PairTests(unittest.TestCase):
    def test_aa_and_ab_pairs_look_identical_to_the_judge(self):
        cases = good_rows()
        pairs = q.build_pairs(outputs_for(cases), cases, seed=3)
        self.assertEqual(len(pairs), 3 * len(cases))
        self.assertEqual(sorted(p.kind for p in pairs).count("AA"), len(cases))
        for case in cases:
            views = [p.view for p in pairs if p.case_id == case["id"]]
            stripped = [{k: v for k, v in view.items() if k != "pair_id"} for view in views]
            self.assertTrue(all(s == stripped[0] for s in stripped))
        blob = json.dumps([p.view for p in pairs])
        for leak in ("A1", "A2", "B1", "B2", '"AA"', '"AB"', "evidence"):
            self.assertNotIn(leak, blob)
        self.assertEqual({len(p.pair_id) for p in pairs}, {12})

    def test_sides_are_randomized_and_seeded(self):
        cases = [row(f"c-{i:02d}", "open_gen", EN_OPEN + str(i), {"type": "rubric", "rubric": "r"})
                 for i in range(20)]
        outs = outputs_for(cases)
        pairs = q.build_pairs(outs, cases, seed=1)
        self.assertEqual({p.left[0] for p in pairs if p.kind == "AB"}, {"A", "B"})
        again = q.build_pairs(outs, cases, seed=1)
        self.assertEqual([(p.pair_id, p.left) for p in pairs], [(p.pair_id, p.left) for p in again])
        self.assertNotEqual([p.pair_id for p in pairs], [p.pair_id for p in q.build_pairs(outs, cases, 2)])

    def test_long_prompt_is_cut_to_head_and_tail(self):
        cases = [row("long", "open_gen", "h" * 5000 + "TAIL", {"type": "rubric", "rubric": "r"})]
        view = q.build_pairs(outputs_for(cases), cases, 0)[0].view
        self.assertTrue(view["prompt"].endswith("TAIL"))
        self.assertIn("characters omitted", view["prompt"])

    def test_missing_arm_output_raises(self):
        cases = good_rows()
        outs = outputs_for(cases)
        del outs["B2"]["en-open"]
        with self.assertRaises(ValueError):
            q.build_pairs(outs, cases, 0)


class JudgeTests(unittest.TestCase):
    def _run(self, mode, n_cases=3):
        cases = [row(f"c-{i}", "open_gen", EN_OPEN + str(i), {"type": "rubric", "rubric": "r"})
                 for i in range(n_cases)]
        pairs = q.build_pairs(outputs_for(cases), cases, 0)
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp, "judge.py")
            script.write_text(FAKE_JUDGE)
            cfg = q.JudgeConfig(argv=(sys.executable, str(script), mode, str(Path(tmp, "n")),
                                      "--model", "fake-1", "{prompt}"),
                                model="fake-1", batch_size=4, parallelism=2)
            return pairs, q.run_judge(pairs, cfg)

    def test_all_pairs_get_verdicts_and_raw_is_kept(self):
        pairs, (verdicts, raw) = self._run("ok")
        self.assertEqual(set(verdicts), {p.pair_id for p in pairs})
        self.assertEqual(len(raw), 3)  # 9 pairs in batches of 4
        self.assertTrue(all(r["stdout"] for r in raw))

    def test_one_retry_recovers_a_bad_batch(self):
        pairs, (verdicts, raw) = self._run("flaky", n_cases=1)
        self.assertEqual(len(verdicts), 3)
        self.assertEqual([r["attempt"] for r in raw], [1, 2])

    def test_malformed_or_missing_verdicts_raise(self):
        for mode in ("garbage", "drop"):
            with self.assertRaises(q.JudgeError):
                self._run(mode, n_cases=1)

    def _selftest(self, mode):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "judge.py").write_text(FAKE_JUDGE)
            Path(tmp, "judge.json").write_text(json.dumps({
                "argv": [sys.executable, str(Path(tmp, "judge.py")), mode, str(Path(tmp, "n")),
                         "--model", "fake-1", "{prompt}"],
                "model": "fake-1"}))
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                rc = q.main(["judge-selftest", "--judge-config", str(Path(tmp, "judge.json"))])
        return rc, printed.getvalue().splitlines()[-1]

    def test_selftest_passes_a_judge_that_separates_the_fixture(self):
        self.assertEqual(self._selftest("answer"), (0, "selftest passed"))

    def test_selftest_names_the_pairs_a_lenient_judge_gets_wrong(self):
        self.assertEqual(self._selftest("ok"),
                         (1, "selftest FAILED: changed-answer, repetition, empty"))

    def test_config_must_pin_model_and_take_prompt(self):
        with self.assertRaises(ValueError):
            q.JudgeConfig(argv=("judge", "{prompt}"), model="m-9")
        with self.assertRaises(ValueError):
            q.JudgeConfig(argv=("judge", "--model", "m-9"), model="m-9")


class AggregateTests(unittest.TestCase):
    def setUp(self):
        self.cases = good_rows()

    def _verdict(self, outs, ab_verdict="same", aa_verdict="same"):
        pairs = q.build_pairs(outs, self.cases, 0)
        verdicts = {p.pair_id: {"verdict": aa_verdict if p.kind == "AA" else ab_verdict}
                    for p in pairs}
        return q.aggregate(pairs, verdicts, outs, self.cases, {"max_quality_drop": 0.10})

    def answer(self, b_letter):
        return lambda arm, case: f"reasoning {case['id']}\nANSWER: {b_letter if arm[0] == 'B' else 'C'}"

    def test_equivalent_arms_pass(self):
        v = self._verdict(outputs_for(self.cases, self.answer("C")))
        self.assertTrue(v["passed"], v)
        self.assertEqual((v["r_aa"], v["r_ab"], v["A"]["accuracy"]), (1.0, 1.0, 1.0))

    def test_ab_disagreement_beyond_noise_floor_fails(self):
        v = self._verdict(outputs_for(self.cases), ab_verdict="different")
        self.assertFalse(v["passed"])
        self.assertEqual(v["checks"]["equivalence"], False)

    def test_aa_noise_floor_forgives_equal_ab_noise(self):
        v = self._verdict(outputs_for(self.cases), ab_verdict="different", aa_verdict="different")
        self.assertEqual((v["r_aa"], v["r_ab"]), (0.0, 0.0))
        self.assertTrue(v["checks"]["equivalence"])

    def test_accuracy_drop_fails(self):
        v = self._verdict(outputs_for(self.cases, self.answer("A")))
        self.assertEqual((v["A"]["accuracy"], v["B"]["accuracy"]), (1.0, 0.0))
        self.assertFalse(v["passed"])
        self.assertEqual(v["checks"]["accuracy"], False)

    def test_accuracy_drop_beyond_the_point_gate_fails_inside_the_quality_drop(self):
        """r2 lost 6.25 points of accuracy and passed, because accuracy shared the 10% quality gate."""
        cases = [row(f"choice-{i}", "qa_choice", EN_CHOICE, {"type": "choice", "answer": "C"})
                 for i in range(16)]
        wrong = {"choice-0", "choice-1"}
        outs = outputs_for(cases, lambda arm, case: "ANSWER: " + (
            "A" if arm == "B1" and case["id"] in wrong else "C"))
        pairs = q.build_pairs(outs, cases, 0)
        verdicts = {p.pair_id: {"verdict": "same"} for p in pairs}

        def verdict(**gates):
            return q.aggregate(pairs, verdicts, outs, cases, {"max_quality_drop": 0.10, **gates})

        self.assertEqual(verdict()["B"]["accuracy"], 30 / 32)
        self.assertTrue(verdict()["passed"])
        self.assertFalse(verdict(max_accuracy_drop_pp=5)["checks"]["accuracy"])
        self.assertTrue(verdict(max_accuracy_drop_pp=6.25)["checks"]["accuracy"])
        self.assertEqual(verdict(max_accuracy_drop_pp=5)["max_accuracy_drop_pp"], 5)

    def test_truncation_and_degenerate_outputs_fail(self):
        outs = outputs_for(self.cases)
        for cid in outs["B1"]:
            outs["B1"][cid]["finish_reason"] = "length"
        self.assertFalse(self._verdict(outs)["checks"]["truncation"])
        outs = outputs_for(self.cases)
        outs["B2"]["en-open"]["content"] = "loop " * 400
        v = self._verdict(outs)
        self.assertFalse(v["checks"]["degenerate"])
        self.assertFalse(v["passed"])

    def test_one_flaky_degenerate_case_inside_the_band_passes(self):
        """The mtp-off A/A failed all three cases on one GPQA question that returns empty content
        in A1, B1 and B2 but not A2: 2/96 against 1/96, which a zero-tolerance gate rejects."""
        cases = [row(f"q-{i}", "open_gen", EN_OPEN, {"type": "rubric", "rubric": "r"})
                 for i in range(48)]
        flaky = "q-0"
        outs = outputs_for(cases)
        for arm in ("A1", "B1", "B2"):
            outs[arm][flaky] = {"content": "", "reasoning": "", "finish_reason": "length",
                                "prompt_tokens": 1}
        pairs = q.build_pairs(outs, cases, 0)
        verdicts = {p.pair_id: {"verdict": "same"} for p in pairs}

        def verdict(drop):
            return q.aggregate(pairs, verdicts, outs, cases, {"max_quality_drop": drop})

        self.assertEqual((verdict(0.10)["A"]["degenerate"], verdict(0.10)["B"]["degenerate"]),
                         (1 / 96, 2 / 96))
        self.assertTrue(verdict(0.10)["checks"]["degenerate"])
        self.assertFalse(verdict(0.0)["checks"]["degenerate"])


if __name__ == "__main__":
    unittest.main()
