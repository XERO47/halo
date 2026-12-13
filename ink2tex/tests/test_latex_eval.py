"""The scorer's normalization keeps the six pilot layouts apart and accepts only equivalent spellings."""

import pytest

from ink2tex.latex_eval import extract_answer, is_well_formed, layout_of, normalize_latex, score_row

GOLD = {
    "integer": "23",
    "power": "2^{3}",
    "fraction": r"\frac{2}{3}",
    "minus": "2-3",
    "plus": "2+3",
    "times": r"2\times 3",
}


@pytest.mark.parametrize(
    ("variant", "gold"),
    [
        ("2^3", "2^{3}"),
        (r"\frac23", r"\frac{2}{3}"),
        (r"\dfrac{2}{3}", r"\frac{2}{3}"),
        (r"$2 \times 3$", r"2\times 3"),
        (r"2\times3", r"2\times 3"),
        ("2 - 3", "2-3"),
        (r"\frac2{3}", r"\frac{2}{3}"),
        (r"\frac{2}3", r"\frac{2}{3}"),
    ],
)
def test_equivalent_spellings_match(variant, gold):
    assert normalize_latex(variant) == normalize_latex(gold)


def test_layouts_stay_distinct():
    forms = {normalize_latex(v) for v in GOLD.values()}
    assert len(forms) == 6
    assert {name: layout_of(text) for name, text in GOLD.items()} == {n: n for n in GOLD}


@pytest.mark.parametrize(
    ("wrong", "gold"),
    [
        ("2^{3}", "23"),
        (r"2\cdot 3", r"2\times 3"),
        ("32", "23"),
        (r"\frac{3}{2}", r"\frac{2}{3}"),
        ("2^{34}", "2^{3}4"),
    ],
)
def test_different_expressions_do_not_match(wrong, gold):
    assert normalize_latex(wrong) != normalize_latex(gold)


def test_extract_answer_takes_first_line_before_template_marker():
    assert extract_answer("\n 2^{3}\nexplanation") == "2^{3}"
    assert extract_answer("23<extra_id_1>User") == "23"


def test_well_formed():
    assert is_well_formed(r"\frac{12}{3}")
    assert not is_well_formed(r"\frac{12}")
    assert not is_well_formed("2^{3")
    assert not is_well_formed(r"\foo{3}")
    assert not is_well_formed("")


def test_score_row_fields():
    row = score_row("2^3\n", "2^{3}")
    assert row["exact"] and not row["raw_exact"] and row["layout_correct"] and row["cer"] == 0
    miss = score_row("23", "2^{3}")
    assert not miss["exact"] and miss["digits_correct"] and not miss["layout_correct"] and miss["edit_distance"] == 3
