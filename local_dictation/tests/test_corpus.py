from copy import deepcopy
from pathlib import Path
import unittest

from dictation.corpus import check_predictions, index, normalize, pack_grpo, read_jsonl, score, validate


CASES = read_jsonl(Path(__file__).resolve().parents[1] / "data" / "seed.jsonl")


class CorpusTests(unittest.TestCase):
    def test_gold_cases_and_guard_checks_validate(self):
        validate(CASES)
        for row in CASES:
            self.assertEqual(score(row, row["target"])["reward"], 1.0)

    def test_meeting_repair_preserves_only_final_time(self):
        case = CASES[0]
        self.assertEqual(score(case, "Let's meet at two.")["reward"], 1.0)
        for wrong in ["Let's meet at five.", "Let's meet at 2 or 5."]:
            self.assertTrue(score(case, wrong)["critical_error"])

    def test_alternatives_are_preserved(self):
        case = CASES[2]
        self.assertTrue(score(case, case["raw"])["accepted"])
        self.assertTrue(score(case, "Could we do 2 on Friday? Either works for me.")["critical_error"])

    def test_quotation_boundaries_are_preserved(self):
        case = next(row for row in CASES if row["family"] == "narrated-repair")
        without_quotation = case["target"].replace("“", "").replace("”", "")
        self.assertFalse(score(case, without_quotation)["accepted"])

    def test_decimal_and_negation_are_distinct(self):
        self.assertNotEqual(normalize("1.5"), normalize("15"))
        self.assertNotEqual(normalize("I can join."), normalize("I can’t join."))
        self.assertEqual(normalize("I can’t join."), normalize("I can't join!"))

    def test_prefaces_and_empty_output_are_rejected(self):
        case = CASES[0]
        for bad in ["Output: " + case["target"], "", "Here is the cleaned text: good."]:
            self.assertEqual(score(case, bad)["reward"], -1.0)

    def test_family_and_speaker_cannot_leak(self):
        two_cases = deepcopy([CASES[0], next(c for c in CASES if c["split"] == "dev")])
        for field, value in (("family", "shared"), ("speaker_id", "same speaker")):
            with self.subTest(field=field):
                records = deepcopy(two_cases)
                for row in records:
                    row[field] = value
                with self.assertRaisesRegex(ValueError, "overlaps splits"):
                    validate(records)

    def test_predictions_must_cover_exact_ids(self):
        selected = {CASES[0]["id"]: CASES[0]}
        with self.assertRaisesRegex(ValueError, "Missing"):
            check_predictions(selected, [], "text")
        with self.assertRaisesRegex(ValueError, "unknown"):
            check_predictions(selected, [{"id": "unknown", "text": ""}], "text")

    def test_grpo_uses_sampled_candidates_and_skips_tied_groups(self):
        case = CASES[0]
        second = CASES[1]
        data = {row["id"]: row for row in (case, second)}
        groups, skipped = pack_grpo(data, {
            case["id"]: [case["target"], "", case["raw"], case["target"]],
            second["id"]: [second["target"], second["target"]],
        })
        self.assertEqual(skipped, 1)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["rewards"], [1.0, -1.0])
        self.assertNotIn(case["target"], groups[0]["prompt"][-1]["content"])

    def test_grpo_refuses_held_out_splits(self):
        with self.assertRaisesRegex(ValueError, "training split"):
            pack_grpo(index(CASES, "test"), {})

    def test_clock_suffixes_keep_the_number(self):
        self.assertEqual(normalize("2pm"), normalize("2 p.m."))
        self.assertEqual(score(CASES[0], "Let's meet at 2pm.")["critical_error"], False)
        self.assertNotEqual(normalize("5 amps"), normalize("5 am ps"))

    def test_chatter_and_explanations_around_a_reference_are_framing(self):
        case = CASES[0]
        for bad in ["Sure! Let's meet at 2.", "Let's meet at 2.\n\nI removed the abandoned time."]:
            self.assertEqual(score(case, bad)["reward"], -1.0)
        filler_case = next(row for row in CASES if row["kind"] == "filler")
        self.assertGreater(score(filler_case, filler_case["raw"])["reward"], -1.0)


if __name__ == "__main__":
    unittest.main()
