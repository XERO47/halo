"""Deterministic scoring of LaTeX transcriptions against gold, with no model in the loop.

Predictions are first cut to the answer (``extract_answer``), then compared raw and after ``normalize_latex``, which
removes spacing and math delimiters and rewrites equivalent spellings of the same expression (``^3`` and ``^{3}``,
``\\dfrac`` and ``\\frac``). Metadata (layout, bundle, writer) is used only to group scores after inference.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from statistics import mean

LAYOUTS = ("integer", "power", "fraction", "minus", "plus", "times")
_KNOWN_COMMANDS = {"frac", "times", "cdot", "div", "pm", "mp", "sqrt"}
_LAYOUT_PATTERNS = {
    "integer": re.compile(r"\d+"),
    "power": re.compile(r"\d+\^\{\d+\}"),
    "fraction": re.compile(r"\\frac\{\d+\}\{\d+\}"),
    "minus": re.compile(r"\d+-\d+"),
    "plus": re.compile(r"\d+\+\d+"),
    "times": re.compile(r"\d+\\times\d+"),
}


def extract_answer(text: str) -> str:
    """The first non-empty line of a completion, cut before any chat-template marker."""
    text = text.split("<extra_id", 1)[0]
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _brace(match: re.Match) -> str:
    return match.group(1) + "{" + match.group(2) + "}"


def normalize_latex(text: str) -> str:
    """Canonical spelling: no whitespace, delimiters or spacing commands; single-token scripts and fraction arguments
    braced; ``\\dfrac``/``\\tfrac`` as ``\\frac``; ``\\left``/``\\right`` dropped; ``\\cdot``/``\\times`` kept apart."""
    s = text.strip()
    s = re.sub(r"^\\\[|\\\]$|^\\\(|\\\)$", "", s)
    s = s.strip("$")
    s = re.sub(r"\\[,;:! ]", "", s)
    s = re.sub(r"\\(?:left|right)(?![a-zA-Z])", "", s)
    s = re.sub(r"\\[dt]frac(?![a-zA-Z])", r"\\frac", s)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"(\^|_)([0-9a-zA-Z])", _brace, s)
    # \frac23 -> \frac{2}{3}, \frac2{3} -> \frac{2}{3}, \frac{2}3 -> \frac{2}{3}
    s = re.sub(r"\\frac([0-9a-zA-Z])([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac([0-9a-zA-Z])\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac(\{[^{}]*\})([0-9a-zA-Z])", r"\\frac\1{\2}", s)
    return s


def is_well_formed(text: str) -> bool:
    """Balanced braces, only known commands, and two brace groups after every ``\\frac``: a static check, not a
    renderer."""
    s = normalize_latex(text)
    if not s:
        return False
    depth = 0
    for char in s:
        depth += {"{": 1, "}": -1}.get(char, 0)
        if depth < 0:
            return False
    if depth:
        return False
    if any(cmd not in _KNOWN_COMMANDS for cmd in re.findall(r"\\([a-zA-Z]+)", s)):
        return False
    for match in re.finditer(r"\\frac", s):
        if not re.match(r"\{[^{}]*\}\{[^{}]*\}", s[match.end() :]):
            return False
    return bool(re.fullmatch(r"[0-9a-zA-Z\\{}^_+\-=().,/*\[\]]+", s))


def layout_of(text: str) -> str | None:
    """The pilot layout a normalized expression has, or ``None`` for any other shape."""
    s = normalize_latex(text)
    for name, pattern in _LAYOUT_PATTERNS.items():
        if pattern.fullmatch(s):
            return name
    return None


def levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def score_row(prediction: str, gold: str) -> dict:
    """Per-row measures; ``prediction`` is the raw completion."""
    answer = extract_answer(prediction)
    pred_n, gold_n = normalize_latex(answer), normalize_latex(gold)
    distance = levenshtein(pred_n, gold_n)
    return {
        "answer": answer,
        "raw_exact": answer == gold.strip(),
        "exact": pred_n == gold_n,
        "edit_distance": distance,
        "cer": distance / max(len(gold_n), 1),
        "digits_correct": re.sub(r"\D", "", answer) == re.sub(r"\D", "", gold),
        "layout_correct": layout_of(answer) == layout_of(gold),
        "well_formed": is_well_formed(answer),
    }


def _summary(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "exact": mean(r["exact"] for r in rows),
        "raw_exact": mean(r["raw_exact"] for r in rows),
        "cer": mean(r["cer"] for r in rows),
        "edit_distance": mean(r["edit_distance"] for r in rows),
        "digit_accuracy": mean(r["digits_correct"] for r in rows),
        "layout_accuracy": mean(r["layout_correct"] for r in rows),
        "well_formed": mean(r["well_formed"] for r in rows),
    }


def _source(writer: str) -> str:
    return "uji2" if writer.startswith("uji2_") else "pendigits"


def bundle_bootstrap(rows: list[dict], *, key: str = "exact", draws: int = 2000, seed: int = 0) -> list[float]:
    """95% interval of the mean of ``key``, resampling whole bundles (six layouts sharing ink) with replacement."""
    bundles = defaultdict(list)
    for row in rows:
        bundles[row["bundle"]].append(row[key])
    groups = list(bundles.values())
    rng = random.Random(seed)
    stats = []
    for _ in range(draws):
        sample = [rng.choice(groups) for _ in groups]
        stats.append(sum(map(sum, sample)) / sum(map(len, sample)))
    stats.sort()
    return [stats[int(0.025 * draws)], stats[int(0.975 * draws) - 1]]


def paired_bootstrap(a: list[dict], b: list[dict], *, draws: int = 2000, seed: int = 0) -> dict:
    """Difference in normalized exact match, ``b`` minus ``a``, on the same rows, resampling bundles."""
    by_bundle = defaultdict(list)
    for left, right in zip(a, b, strict=True):
        assert left["id"] == right["id"]
        by_bundle[left["bundle"]].append(right["exact"] - left["exact"])
    groups = list(by_bundle.values())
    observed = sum(map(sum, groups)) / sum(map(len, groups))
    rng = random.Random(seed)
    stats = sorted(
        sum(map(sum, s)) / sum(map(len, s)) for s in ([rng.choice(groups) for _ in groups] for _ in range(draws))
    )
    return {
        "difference": observed,
        "ci95": [stats[int(0.025 * draws)], stats[int(0.975 * draws) - 1]],
        "share_draws_le_zero": sum(x <= 0 for x in stats) / draws,
    }


def evaluate(predictions: dict[str, str], examples: list[dict], meta: list[dict]) -> dict:
    """Score ``predictions`` (id -> raw completion) on ``examples`` (id, messages) joined to ``meta`` by position."""
    rows = []
    for example, info in zip(examples, meta, strict=True):
        gold = example["messages"][-1]["content"]
        row = score_row(predictions[example["id"]], gold)
        row.update(
            id=example["id"],
            gold=gold,
            layout=info["layout"],
            bundle=info["bundle"],
            writer=info["writer"],
            source=_source(info["writer"]),
            operand_digits=len(re.sub(r"\D", "", gold)),
        )
        rows.append(row)
    bundles = defaultdict(list)
    for row in rows:
        bundles[row["bundle"]].append(row["exact"])
    report = {
        "overall": _summary(rows),
        "exact_ci95_bundle_bootstrap": bundle_bootstrap(rows),
        "full_bundle_accuracy": mean(all(v) for v in bundles.values()),
        "bundles": len(bundles),
        "by_layout": {
            name: _summary([r for r in rows if r["layout"] == name])
            for name in [*LAYOUTS, *sorted({r["layout"] for r in rows} - set(LAYOUTS))]
        },
        "by_source": {s: _summary([r for r in rows if r["source"] == s]) for s in ("uji2", "pendigits")},
        "by_digit_count": {n: _summary([r for r in rows if r["operand_digits"] == n]) for n in (2, 3, 4)},
        "by_writer": {
            w: _summary([r for r in rows if r["writer"] == w])["exact"] for w in sorted({r["writer"] for r in rows})
        },
    }
    confusion = defaultdict(lambda: defaultdict(int))
    for row in rows:
        confusion[row["layout"]][layout_of(row["answer"]) or "other"] += 1
    report["layout_confusion"] = {k: dict(v) for k, v in confusion.items()}
    return {"report": report, "rows": rows}
