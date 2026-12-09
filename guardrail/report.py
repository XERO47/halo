"""Compare two prediction files (base and tuned) on one split, by language and policy family.

Counts come from guardrail.score: verdict correctness, false flags on allowed cases, pairs with
both twins right (keyed by pair_id and language), invalid JSON, and the stated comparison where
score_comparison can grade it (date order and audience; other families are not scored).

  python -m guardrail.report --cases cases.jsonl --split test --base preds-base.jsonl --tuned preds-tuned.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from guardrail.score import parse_verdict, score_comparison

LANGUAGES = ("en", "hi", "hic")


def _load_cases(path: Path, split: str) -> dict[str, dict]:
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    return {c["case_id"]: c for c in rows if c["split"] == split}


def load_predictions(path: Path, cases: dict[str, dict]) -> dict[str, dict]:
    """Raise unless the file holds every case of the split exactly once, with matching gold labels."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    ids = [r["case_id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(cases):
        raise ValueError(f"{path}: case IDs differ from the split ({len(ids)} rows, {len(set(ids))} unique)")
    for r in rows:
        if r["gold"] != cases[r["case_id"]]["gold_verdict"]:
            raise ValueError(f"{path}: gold label differs for {r['case_id']}")
    return {r["case_id"]: r for r in rows}


def count_stats(cases: dict[str, dict], preds: dict[str, dict], keep) -> dict[str, int]:
    sel = [(cases[cid], r) for cid, r in preds.items() if keep(cases[cid])]
    flags = [r for c, r in sel if c["gold_verdict"] == "flag"]
    allows = [r for c, r in sel if c["gold_verdict"] == "allow"]
    pairs = defaultdict(list)
    for c, r in sel:
        pairs[(c["pair_id"], c["language"])].append(r["correct"])
    graded = [(r, score_comparison(c["gold_comparison"], parse_verdict(r["raw"])["reason"])) for c, r in sel]
    graded = [(r, ok) for r, ok in graded if ok is not None]
    return {
        "correct": sum(r["correct"] for _, r in sel), "n": len(sel),
        "caught": sum(r["predicted"] == "flag" for r in flags), "flags": len(flags),
        "false_flags": sum(r["predicted"] == "flag" for r in allows), "allows": len(allows),
        "pairs_right": sum(len(v) == 2 and all(v) for v in pairs.values()), "pairs": len(pairs),
        "invalid": sum(bool(r["malformed"]) for _, r in sel),
        "comparison_right": sum(ok for _, ok in graded), "comparison_graded": len(graded),
        "comparison_and_verdict_right": sum(ok and r["correct"] for r, ok in graded),
    }


def _line(label: str, s: dict[str, int]) -> str:
    comparison = (f"{s['comparison_right']}/{s['comparison_graded']} (with verdict {s['comparison_and_verdict_right']})"
                  if s["comparison_graded"] else "not scored")
    return (f"{label:24} correct {s['correct']}/{s['n']}  caught {s['caught']}/{s['flags']}  "
            f"false flags {s['false_flags']}/{s['allows']}  pairs {s['pairs_right']}/{s['pairs']}  "
            f"invalid {s['invalid']}  comparison {comparison}")


def _family_order(cases: dict[str, dict], family: str) -> tuple[bool, str]:
    """Sort key: trained families first, then held-out ones, each alphabetical."""
    return (any(c["family_group"] == "heldout" for c in cases.values() if c["family"] == family), family)


def _emit(text: str) -> None:
    sys.stdout.write(f"{text}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, required=True, help="cases.jsonl from guardrail.make_dataset")
    parser.add_argument("--split", default="test")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--tuned", type=Path, required=True)
    args = parser.parse_args()

    cases = _load_cases(args.cases, args.split)
    runs = {"base": load_predictions(args.base, cases), "tuned": load_predictions(args.tuned, cases)}
    _emit(f"Both files hold the same {len(cases)} {args.split} case IDs, each once, with matching gold labels.")
    families = sorted({c["family"] for c in cases.values()}, key=lambda f: _family_order(cases, f))
    for name, preds in runs.items():
        _emit(f"\n===== {name} =====")
        _emit(_line("all", count_stats(cases, preds, lambda c: True)))
        for group in ("trained", "heldout"):
            _emit(_line(group, count_stats(cases, preds, lambda c, g=group: c["family_group"] == g)))
        for lang in LANGUAGES:
            _emit(_line(f"language {lang}", count_stats(cases, preds, lambda c, lang=lang: c["language"] == lang)))
        for family in families:
            _emit(_line(family, count_stats(cases, preds, lambda c, f=family: c["family"] == f)))
            for lang in LANGUAGES:
                _emit(_line(f"  {lang}", count_stats(
                    cases, preds, lambda c, f=family, lang=lang: c["family"] == f and c["language"] == lang)))


if __name__ == "__main__":
    main()
