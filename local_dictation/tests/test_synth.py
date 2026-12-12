import random
import unittest
from pathlib import Path

from dictation import synth
from dictation.corpus import contains, normalize, read_jsonl, score, validate

ROOT = Path(__file__).resolve().parents[1]
SEED = read_jsonl(ROOT / "data" / "seed.jsonl")


def build(total, name="sft", split="train", seen=None):
    rng = random.Random(7)
    seen = set() if seen is None else seen
    frames, polarity, prefix = (
        (synth.DEV_FRAMES, synth.DEV_POLARITY, "syn-dev-") if split == "dev"
        else (synth.TRAIN_FRAMES, synth.TRAIN_POLARITY, "syn-")
    )
    cases, _ = synth.generate(name, split, prefix, frames, polarity, total, rng, seen)
    return cases


class SynthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seen = {tuple(normalize(case["raw"])) for case in SEED}
        cls.train = build(240, seen=seen)
        cls.dev = build(60, "dev", "dev", seen)

    def test_quotas_follow_the_plan_shares(self):
        quotas = synth.scaled_quotas(1200)
        self.assertEqual(sum(quotas.values()), 1200)
        self.assertEqual(quotas["one"], 420)
        self.assertEqual(sum(quotas[k] for k in synth.PLAN["multi-correction"]), 240)
        self.assertEqual(sum(quotas[k] for k in synth.PLAN["preservation"]), 360)
        self.assertEqual(quotas["filler"], 180)
        self.assertEqual(len(self.train), 240)

    def test_cases_validate_with_the_authored_seed(self):
        validate(SEED + self.train + self.dev)

    def test_every_reference_passes_and_every_repair_tests_a_superseded_value(self):
        for case in self.train + self.dev:
            self.assertTrue(score(case, case["target"])["accepted"], case["id"])
            if case["kind"] == "repair":
                self.assertTrue(case["forbid"], case["id"])
                self.assertTrue(any(contains(normalize(case["raw"]), f) for f in case["forbid"]), case["id"])
                self.assertTrue(score(case, case["raw"])["critical_error"], case["id"])

    def test_preservation_cases_reject_dropping_an_option(self):
        for case in self.train:
            if case["subtype"] in {"alternative", "uncertainty", "history"}:
                present = next(form for form in case["require"][-1] if form in case["target"])
                trimmed = case["target"].replace(present, "").replace("  ", " ")
                self.assertLess(score(case, trimmed)["reward"], 1.0, case["id"])

    def test_no_held_out_scenario_terms(self):
        for case in self.train + self.dev:
            self.assertIsNone(synth.BLOCKED.search(case["raw"]), case["id"])

    def test_dev_families_are_disjoint_from_training(self):
        self.assertFalse({c["family"] for c in self.train} & {c["family"] for c in self.dev})

    def test_generation_is_deterministic(self):
        again = build(240, seen={tuple(normalize(case["raw"])) for case in SEED})
        self.assertEqual([c["raw"] for c in again], [c["raw"] for c in self.train])


if __name__ == "__main__":
    unittest.main()
