"""CPU tests for the guardrail dataset, splits, exporter and scorer."""

from __future__ import annotations

import argparse
import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guardrail.export_rows import sft_row
from guardrail.facts import HELDOUT_FACTORIES, TRAIN_FACTORIES
from guardrail.make_dataset import build_corpus
from guardrail.prompts import build_eval_messages
from guardrail.render import LANGUAGES, render_case
from guardrail.score import aggregate, parse_verdict, score_prediction
from guardrail.splits import assign_template_slot


def _corpus(train=6, val=2, test=3, heldout_test=3):
    args = argparse.Namespace(
        train_pairs_per_family=train,
        val_pairs_per_family=val,
        test_pairs_per_family=test,
        heldout_test_pairs_per_family=heldout_test,
        smoke=False,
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


if __name__ == "__main__":
    unittest.main()
