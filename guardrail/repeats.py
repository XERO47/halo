"""Summarize repeated base-versus-adapter runs on one split: each run, then mean, min and max.

Files pair up by position (first base file with first tuned file, and so on); each must hold
every case of the split once, as guardrail.report.load_predictions checks.

  python -m guardrail.repeats --cases cases.jsonl --split test \
      --base base-s1.jsonl base-s2.jsonl base-s3.jsonl --tuned v2rf-s1.jsonl v2rf-s2.jsonl v2rf-s3.jsonl
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

from guardrail.report import LANGUAGES, count_stats, load_cases, load_predictions

METRICS = ("correct", "caught", "false_flags", "pairs_right", "invalid", "comparison_right")


def _slices(cases: dict[str, dict]) -> dict[str, object]:
    slices = {"all": lambda c: True,
              "trained": lambda c: c["family_group"] == "trained",
              "heldout": lambda c: c["family_group"] == "heldout"}
    slices.update({f"language {lang}": (lambda c, lang=lang: c["language"] == lang) for lang in LANGUAGES})
    for family in sorted({c["family"] for c in cases.values()}):
        slices[family] = lambda c, f=family: c["family"] == f
    return slices


def format_range(values: list[int]) -> str:
    if len(set(values)) == 1:
        return f"{values[0]}"
    return f"{statistics.mean(values):.1f} [{min(values)}-{max(values)}]"


def _emit(text: str) -> None:
    sys.stdout.write(f"{text}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--base", type=Path, nargs="+", required=True)
    parser.add_argument("--tuned", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if len(args.base) != len(args.tuned):
        raise ValueError("--base and --tuned need the same number of files, paired by position")

    cases = load_cases(args.cases, args.split)
    runs = {"base": [load_predictions(p, cases) for p in args.base],
            "tuned": [load_predictions(p, cases) for p in args.tuned]}
    _emit(f"{len(args.base)} paired runs; every file holds the same {len(cases)} {args.split} case IDs once.")
    for name, preds_list in runs.items():
        changed = sum(len({p[cid]["predicted"] for p in preds_list}) > 1 for cid in cases)
        _emit(f"\n===== {name}: verdict differs across runs on {changed} of {len(cases)} cases =====")
        for label, keep in _slices(cases).items():
            stats = [count_stats(cases, p, keep) for p in preds_list]
            per_run = "  ".join(f"run{i + 1} " + "/".join(str(s[m]) for m in METRICS) for i, s in enumerate(stats))
            agg = "  ".join(f"{m} {format_range([s[m] for s in stats])}" for m in METRICS)
            _emit(f"{label:22} n {stats[0]['n']}  {agg}\n{'':22} {per_run}")


if __name__ == "__main__":
    main()
