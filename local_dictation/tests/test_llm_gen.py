import unittest

from dictation.corpus import score
from dictation.llm_gen import check, number_alternates, parse_cases


def item(raw, intended, facts, dropped=()):
    return {"transcript": raw, "intended": intended, "final_facts": list(facts), "superseded": list(dropped)}


class CheckTests(unittest.TestCase):
    def test_a_clean_correction_is_kept_with_both_number_forms_guarded(self):
        case, reason = check(item("Let's meet at five, no, two on Friday.", "Let's meet at two on Friday.",
                                  ["two", "Friday"], ["five"]), "one", "sft")
        self.assertIsNone(reason)
        self.assertEqual(case["forbid"], ["five", "5"])
        self.assertTrue(score(case, "Let's meet at 2 on Friday.")["reward"] >= 0)
        self.assertTrue(score(case, "Let's meet at 5 on Friday.")["critical_error"])

    def test_a_kept_superseded_value_is_rejected(self):
        _, reason = check(item("Meet at five, no, two.", "Meet at two, not five.", ["two"], ["five"]), "one", "sft")
        self.assertEqual(reason, "superseded phrase kept")

    def test_a_correction_needs_a_correction_word(self):
        _, reason = check(item("The ceremony is at the grove, at the pavilion.", "The ceremony is at the pavilion.",
                               ["pavilion"], ["grove"]), "one", "sft")
        self.assertEqual(reason, "correction without a correction word")

    def test_a_rewritten_target_is_rejected(self):
        _, reason = check(item("I'll be there at five, no, two.", "Expect me around 2 pm, thanks a lot.",
                               ["2 pm"], ["five"]), "one", "sft")
        self.assertIsNotNone(reason)

    def test_preservation_must_copy_and_filler_must_only_delete(self):
        _, reason = check(item("Five or two works.", "Two works.", ["Two"]), "alternative", "sft")
        self.assertEqual(reason, "preserved text changed")
        _, reason = check(item("Um, send the deck to Bea.", "Please send the deck to Bea.", ["Bea"]), "filler", "sft")
        self.assertEqual(reason, "filler case is not a pure deletion")
        case, reason = check(item("Um, send the, the deck to Bea.", "Send the deck to Bea.", ["Bea"]), "filler", "sft")
        self.assertIsNone(reason)

    def test_spoken_quote_markers_may_become_quotation_marks(self):
        case, reason = check(item("Bea said, quote, no, make it Friday, end quote.", "Bea said, “No, make it Friday.”",
                                  ["Bea", "Friday"]), "quotation", "sft")
        self.assertIsNone(reason, reason)

    def test_held_out_terms_and_markers_are_reserved_for_test(self):
        raw = "Book the dentist at five, no, two."
        _, reason = check(item(raw, "Book the dentist at two.", ["two"], ["five"]), "one", "sft")
        self.assertEqual(reason, "held-out scenario term")
        _, reason = check(item(raw, "Book the dentist at two.", ["two"], ["five"]), "one", "test")
        self.assertEqual(reason, "test correction without a held-out marker")
        _, reason = check(item("Book it at five, hang on, at two.", "Book it at two.", ["two"], ["five"]), "one", "sft")
        self.assertEqual(reason, "held-out marker outside test")

    def test_late_corrections_may_move_the_value_but_not_add_words(self):
        raw = "The party is on Saturday. Chiara will bring cake. No, the party is on Sunday."
        case, reason = check(item(raw, "The party is on Sunday. Chiara will bring cake.", ["Sunday", "Chiara"],
                                  ["Saturday"]), "late-reversal", "sft")
        self.assertIsNone(reason, reason)
        _, reason = check(item(raw, "Our celebration happens Sunday, and Chiara is in charge of dessert.",
                               ["Sunday", "Chiara"], ["Saturday"]), "late-reversal", "sft")
        self.assertEqual(reason, "intended rewrites the transcript")

    def test_editor_ready_fixes_case_and_end_punctuation_only(self):
        from dictation.llm_gen import editor_ready
        self.assertEqual(editor_ready("yasmin the vet has slots at two or four. bring the card"),
                         "Yasmin the vet has slots at two or four. Bring the card.")
        self.assertEqual(editor_ready("so i'll call, and i think it's fine"), "So I'll call, and I think it's fine.")
        self.assertEqual(editor_ready("She said, “No, make it Friday.”"), "She said, “No, make it Friday.”")
        self.assertEqual(editor_ready("Is it 4:30 p.m. or later?"), "Is it 4:30 p.m. or later?")

    def test_number_alternates_and_parsing(self):
        self.assertEqual(number_alternates("twenty-five chairs"), ["twenty-five chairs", "25 chairs"])
        self.assertEqual(parse_cases('```json\n{"cases": [{"n": 1}]}\n```'), [{"n": 1}])


if __name__ == "__main__":
    unittest.main()
