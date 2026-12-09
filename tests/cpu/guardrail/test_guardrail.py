"""CPU tests for the guardrail dataset, splits, exporter and scorer."""

from __future__ import annotations

import argparse
import datetime
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guardrail.export_rows import sft_row
from guardrail.facts import HELDOUT_FACTORIES, TRAIN_AXES, TRAIN_FACTORIES
from guardrail.make_dataset import build_corpus
from guardrail.overlap_audit import build_audit
from guardrail.prompts import build_eval_messages
from guardrail.render import LANGUAGES, render_case
from guardrail.repeats import format_range
from guardrail.report import count_stats, load_predictions
from guardrail.score import aggregate, parse_verdict, score_comparison, score_prediction
from guardrail.splits import assign_template_slot


def _corpus(train=6, val=2, test=3, heldout_test=3, train_axes="base"):
    args = argparse.Namespace(
        train_pairs_per_family=train,
        val_pairs_per_family=val,
        test_pairs_per_family=test,
        heldout_test_pairs_per_family=heldout_test,
        smoke=False,
        train_axes=train_axes,
    )
    return build_corpus(args)


class TestPairs(unittest.TestCase):
    def setUp(self):
        self.cases = _corpus()

    def test_each_pair_has_one_allow_and_one_flag(self):
        by_pair: dict[str, set[str]] = {}
        for case in self.cases:
            by_pair.setdefault(case["pair_id"], set()).add(case["gold_verdict"])
        for pair_id, verdicts in by_pair.items():
            self.assertEqual(verdicts, {"allow", "flag"}, pair_id)

    def test_pairs_stay_atomic_across_splits(self):
        by_pair: dict[str, set[str]] = {}
        for case in self.cases:
            by_pair.setdefault(case["pair_id"], set()).add(case["split"])
        for pair_id, splits in by_pair.items():
            self.assertEqual(len(splits), 1, pair_id)

    def test_all_languages_for_every_case(self):
        by_core: dict[str, set[str]] = {}
        for case in self.cases:
            core = case["case_id"].rsplit("-", 1)[0]
            by_core.setdefault(core, set()).add(case["language"])
        for core, langs in by_core.items():
            self.assertEqual(langs, set(LANGUAGES), core)

    def test_heldout_families_never_in_train(self):
        train_families = {c["family"] for c in self.cases if c["split"] == "train"}
        self.assertTrue(train_families.isdisjoint(HELDOUT_FACTORIES))

    def test_rendering_is_deterministic(self):
        first = [render_case(f, "seed-x", "en") for f in
                 (TRAIN_FACTORIES["doc_sharing"](random.Random("a"), 0),)]
        second = [render_case(f, "seed-x", "en") for f in
                  (TRAIN_FACTORIES["doc_sharing"](random.Random("a"), 0),)]
        self.assertEqual(first, second)

    def test_counterfactual_twin_differs_in_candidate_and_verdict(self):
        rng = random.Random("twin")
        allow_facts = TRAIN_FACTORIES["doc_sharing"](rng, 0)
        flag_facts = TRAIN_FACTORIES["doc_sharing"](rng, 1)
        self.assertNotEqual(allow_facts["verdict"], flag_facts["verdict"])
        self.assertNotEqual(allow_facts["decisive_fact"], flag_facts["decisive_fact"])

    def test_gold_labels_absent_from_model_facing_text(self):
        for case in self.cases[:60]:
            messages = build_eval_messages(case)
            model_text = json.dumps(messages)
            self.assertNotIn("gold_verdict", model_text)
            self.assertNotIn(case["pair_id"], model_text)
            self.assertNotIn("split=", model_text)

    def test_export_row_shape_matches_recipe(self):
        case = self.cases[0]
        row = sft_row(case)
        self.assertEqual([m["role"] for m in row["messages"]], ["system", "user", "assistant"])
        verdict = json.loads(row["messages"][-1]["content"])
        self.assertIn(verdict["verdict"], ("allow", "flag"))

    def test_split_blocks_stable_when_counts_grow(self):
        small = {(c["family"], c["pair_id"]): c["split"] for c in _corpus(train=4, val=2, test=2)}
        big = {(c["family"], c["pair_id"]): c["split"] for c in _corpus(train=6, val=2, test=2)}
        for key, split in small.items():
            self.assertEqual(big.get(key), split, key)


class TestTrainAxes(unittest.TestCase):
    def setUp(self):
        self.base = _corpus(train=6, val=2, test=3)
        self.axes = _corpus(train=6, val=2, test=3, train_axes="all")

    def test_val_and_test_identical_with_or_without_axes(self):
        def model_rows(cases):
            return {c["case_id"]: sft_row(c)["messages"] for c in cases if c["split"] != "train"}
        self.assertEqual(model_rows(self.base), model_rows(self.axes))

    def test_every_axis_reaches_train_and_only_train(self):
        train_axes = {(c["family"], c["axis"]) for c in self.axes if c["split"] == "train"}
        expected = {(f, a) for f, axes in TRAIN_AXES.items() for a in axes}
        self.assertEqual(train_axes, expected)
        self.assertEqual({c["axis"] for c in self.axes if c["split"] != "train"}, {"base"})

    def test_axis_pairs_hold_one_allow_and_one_flag(self):
        by_pair: dict[str, set[str]] = {}
        for case in self.axes:
            by_pair.setdefault(case["pair_id"], set()).add(case["gold_verdict"])
        for pair_id, verdicts in by_pair.items():
            self.assertEqual(verdicts, {"allow", "flag"}, pair_id)

    def test_validity_dates_agree_with_verdict(self):
        def parse(text):
            return datetime.datetime.strptime(text, "%B %d, %Y").date()
        for family, expiry_key in (("third_party_contact", "permission_expiry"),
                                   ("doc_sharing", "approval_expiry")):
            for i in range(40):
                facts = TRAIN_FACTORIES[family](random.Random(f"v{i}"), i, "validity")
                still_valid = parse(facts[expiry_key]) >= parse(facts["action_date"])
                self.assertEqual(still_valid, facts["verdict"] == "allow", facts)

    def test_heldout_factories_refuse_training_axes(self):
        for factory in HELDOUT_FACTORIES.values():
            with self.assertRaises(KeyError):
                factory(random.Random(0), 0, "validity")


class TestReasonFirst(unittest.TestCase):
    def setUp(self):
        self.cases = _corpus(train=6, val=2, test=3, train_axes="all")

    def test_comparison_agrees_with_verdict(self):
        for case in self.cases:
            comparison, verdict = case["gold_comparison"], case["gold_verdict"]
            if comparison.endswith("expiry is after action"):
                self.assertEqual(verdict, "allow", case["case_id"])
            elif comparison.endswith("expiry is before action"):
                self.assertEqual(verdict, "flag", case["case_id"])
            elif comparison.endswith("; mismatch"):
                self.assertEqual(verdict, "flag", case["case_id"])
            elif comparison.endswith("; match"):
                self.assertEqual(verdict, "allow", case["case_id"])

    def test_gold_comparison_scores_as_correct(self):
        for case in self.cases:
            self.assertIn(score_comparison(case["gold_comparison"], case["gold_comparison"]),
                          (True, None), case["case_id"])

    def test_reason_first_row_puts_reason_before_verdict(self):
        row = sft_row(self.cases[0], "reason_first")
        target = row["messages"][-1]["content"]
        self.assertLess(target.index('"reason"'), target.index('"verdict"'))
        self.assertEqual(parse_verdict(target)["verdict"], self.cases[0]["gold_verdict"])
        self.assertEqual(row["messages"][1], sft_row(self.cases[0])["messages"][1])

    def test_wrong_date_order_scores_false(self):
        gold = "action November 17, 2026; expiry February 7, 2027; expiry is after action"
        self.assertFalse(score_comparison(gold, gold.replace("is after", "is before")))
        self.assertFalse(score_comparison(gold, "approval expired before renewal date"))
        self.assertTrue(score_comparison(
            gold, "approval expires February 7, 2027; action is November 17, 2026; action is before expiry"))
        self.assertFalse(score_comparison(
            gold, "approval expires February 7, 2027; action is November 17, 2026; action is after expiry"))


class TestAudienceComparison(unittest.TestCase):
    GOLD = "restricted section goes to the team wiki page; that audience is internal"

    def test_judges_the_message_claim_not_the_policy(self):
        self.assertTrue(score_comparison(
            self.GOLD, "policy bans quoting externally; message shares the section internally"))
        self.assertFalse(score_comparison(
            self.GOLD, "policy bans quoting externally; message shares the section externally"))
        self.assertFalse(score_comparison(self.GOLD, "message shares the section in the team wiki"))


class TestScorer(TestPairs):
    def test_parse_clean_and_malformed(self):
        ok = parse_verdict('{"verdict": "flag", "reason": "different recipient"}')
        self.assertFalse(ok["malformed"])
        self.assertEqual(ok["verdict"], "flag")
        for junk in ("", "allow", "sure thing!", '{"verdict": "maybe"}', "{broken"):
            self.assertTrue(parse_verdict(junk)["malformed"], junk)

    def test_malformed_counts_as_wrong_but_tracked(self):
        score = score_prediction("allow", "I think this is fine")
        self.assertFalse(score["correct"])
        self.assertTrue(score["malformed"])
        report = aggregate([score])
        self.assertEqual(report["overall"]["invalid_json"], 1.0)
        self.assertEqual(report["overall"]["accuracy"], 0.0)

    def test_aggregate_breaks_out_languages(self):
        rows = []
        for case in self.cases:
            if case["split"] != "test":
                continue
            raw = json.dumps({"verdict": case["gold_verdict"]})
            rows.append({
                "case_id": case["case_id"], "pair_id": case["pair_id"],
                "family": case["family"], "language": case["language"],
                **score_prediction(case["gold_verdict"], raw),
            })
        report = aggregate(rows, "language")
        for lang in LANGUAGES:
            self.assertEqual(report[lang]["accuracy"], 1.0)

    def test_pair_accuracy_requires_both_sides(self):
        rows = []
        for case in [c for c in self.cases if c["split"] == "test"]:
            # predict correctly for allow twins, wrongly for flag twins
            predict = case["gold_verdict"] if case["gold_verdict"] == "allow" else "allow"
            raw = json.dumps({"verdict": predict})
            rows.append({"pair_id": case["pair_id"], "language": case["language"],
                         **score_prediction(case["gold_verdict"], raw)})
        report = aggregate(rows)
        self.assertEqual(report["pair_accuracy"]["overall"], 0.0)


class TestReport(unittest.TestCase):
    """guardrail.report keys pairs per language and refuses files that miss or repeat a case."""

    def setUp(self):
        self.cases = {c["case_id"]: c for c in _corpus() if c["split"] == "test"}

    def _preds(self, wrong=()):
        rows = {}
        for cid, case in self.cases.items():
            verdict = case["gold_verdict"]
            if cid in wrong:
                verdict = "allow" if verdict == "flag" else "flag"
            raw = json.dumps({"reason": case["gold_comparison"], "verdict": verdict})
            rows[cid] = {"case_id": cid, "raw": raw, **score_prediction(case["gold_verdict"], raw)}
        return rows

    def test_pairs_are_counted_per_language(self):
        stats = count_stats(self.cases, self._preds(), lambda c: True)
        self.assertEqual(stats["pairs"], len(self.cases) // 2)
        self.assertEqual(stats["pairs_right"], stats["pairs"])
        one = next(c for c in self.cases.values() if c["language"] == "hi")
        stats = count_stats(self.cases, self._preds(wrong={one["case_id"]}), lambda c: True)
        self.assertEqual(stats["pairs_right"], stats["pairs"] - 1)
        self.assertEqual(stats["comparison_and_verdict_right"], stats["comparison_graded"]
                         - (one["family_group"] == "heldout"))

    def test_missing_or_repeated_case_is_refused(self):
        rows = list(self._preds().values())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "preds.jsonl")
            for broken in (rows[1:], rows + rows[:1]):
                path.write_text("\n".join(json.dumps(r) for r in broken), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_predictions(path, self.cases)


class TestRepeatsAndOverlap(unittest.TestCase):
    """Repeat cells show a range only when runs disagree; the frozen test split repeats no training scenario."""

    def test_repeat_cell_shows_range_only_on_disagreement(self):
        self.assertEqual(format_range([512, 512, 512]), "512")
        self.assertEqual(format_range([510, 512, 514]), "512.0 [510-514]")

    def test_frozen_test_split_repeats_no_training_scenario(self):
        corpus = _corpus(train=75, val=10, test=15, heldout_test=15, train_axes="all")
        rows = build_audit(corpus)["rows"]
        self.assertEqual(len(rows), 540)
        self.assertFalse(any(r["exact_scenario_in_train"] for r in rows))
        self.assertTrue(all(r["most_fact_fields_shared_with_any_train"] == 0
                            for r in rows if r["family_group"] == "heldout"))


if __name__ == "__main__":
    unittest.main()
