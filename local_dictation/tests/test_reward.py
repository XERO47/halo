import unittest

from dictation.reward import combine, rule_grade

CHAIRS = {
    "id": "x", "kind": "repair", "raw": "We need eight chairs and eight tables, no, nine tables for the hall.",
    "target": "We need eight chairs and nine tables for the hall.",
    "require": [["eight chairs", "8 chairs"], ["nine tables", "9 tables"], ["hall"]],
    "forbid": ["eight tables", "8 tables"], "variants": [],
}
QUOTE = {
    "id": "q", "kind": "preserve", "raw": "Rosa said, quote, not eight, nine, unquote.",
    "target": "Rosa said, \"Not eight, nine.\"", "require": [["Rosa"]], "forbid": [], "variants": [],
}


class RuleGradeTest(unittest.TestCase):
    def grade(self, case, answer):
        return rule_grade(case, answer)[0]

    def test_ranking_prefers_kept_facts_over_clean_wrong_facts(self):
        reference = self.grade(CHAIRS, CHAIRS["target"])
        filler_left = self.grade(CHAIRS, "We need eight chairs and nine tables for the hall, I mean.")
        wrong_fact = self.grade(CHAIRS, "We need nine chairs and nine tables for the hall.")
        self.assertEqual(reference, 1.0)
        self.assertEqual(filler_left, 0.5)
        self.assertEqual(wrong_fact, -1.0)

    def test_number_form_is_not_a_lost_fact(self):
        self.assertEqual(self.grade(CHAIRS, "We need 8 chairs and 9 tables for the hall."), 0.8)

    def test_dropping_an_unrevised_word_is_lowest(self):
        case = dict(CHAIRS, target="We need eight chairs and nine tables for the main hall.")
        self.assertEqual(self.grade(case, "We need eight chairs and nine tables for the hall."), -1.0)

    def test_abandoned_value_left_in_is_lowest(self):
        self.assertEqual(self.grade(CHAIRS, "We need eight chairs and eight tables, nine tables for the hall."), -1.0)

    def test_editing_protected_text_is_penalized(self):
        self.assertEqual(self.grade(QUOTE, "Rosa said nine."), -1.0)
        self.assertEqual(self.grade(QUOTE, "Rosa said, \"Not eight, nine,\" okay."), -0.5)


class CombineTest(unittest.TestCase):
    def test_judge_accepts_reviewed_equivalent(self):
        case = dict(CHAIRS, require=[["red one"]], forbid=[], target="Return the red one.")
        rule = rule_grade(case, "Return the red sweater.")
        self.assertEqual(rule[0], -1.0)
        self.assertEqual(combine(case, rule, {"same_facts": True, "clean": True}), 0.8)

    def test_judge_catches_changed_fact(self):
        rule = rule_grade(CHAIRS, "We need 8 chairs and 9 tables for the hall.")
        self.assertEqual(combine(CHAIRS, rule, {"same_facts": False, "clean": True}), -1.0)

    def test_changed_script_is_lowest_whatever_the_judge_says(self):
        rule = rule_grade(QUOTE, "Rosa said, \"不是八，是九。\"")
        self.assertEqual(rule, (-1.0, "changed language or script"))
        self.assertEqual(combine(QUOTE, rule, {"same_facts": True, "clean": True}), -1.0)

    def test_reference_ignores_judge(self):
        rule = rule_grade(CHAIRS, CHAIRS["target"])
        self.assertEqual(combine(CHAIRS, rule, {"same_facts": False, "clean": False}), 1.0)


if __name__ == "__main__":
    unittest.main()
