"""Summarize repeated dictation.run_eval runs: per-seed counts, mean and range per model and set.

Reads <model>-<set>-s<seed>.jsonl files from one folder, recounts every metric from the scored rows,
and adds the exact McNemar test of DPO against SFT on corrections for each seed:

  python -m dictation.repeats --runs results/rerun --out results/rerun/summary.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from math import comb
from pathlib import Path

from .corpus import read_jsonl

NAME = re.compile(r"(?P<model>[a-z0-9-]+)-(?P<set>test2?|test)-s(?P<seed>\d+)\.jsonl$")


def counts(rows: list[dict]) -> dict[str, int]:
    """Cases accepted overall, corrections fixed, protected and clean cases edited, fillers cleaned, critical."""
    repair = [r for r in rows if r["kind"] == "repair"]
    protected = [r for r in rows if r["kind"] in ("preserve", "clean")]
    filler = [r for r in rows if r["kind"] == "filler"]
    return {"cases": len(rows), "accepted": sum(r["accepted"] for r in rows),
            "corrections_total": len(repair), "corrections_fixed": sum(r["accepted"] for r in repair),
            "protected_total": len(protected), "accidental_edits": sum(not r["accepted"] for r in protected),
            "fillers_total": len(filler), "fillers_cleaned": sum(r["accepted"] for r in filler),
            "critical": sum(r["critical"] for r in rows)}


def mcnemar(first: list[bool], second: list[bool]) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired booleans: (only first right, only second right, p)."""
    x = sum(a and not b for a, b in zip(first, second, strict=True))
    y = sum(b and not a for a, b in zip(first, second, strict=True))
    n = x + y
    if not n:
        return x, y, 1.0
    tail = sum(comb(n, k) for k in range(0, min(x, y) + 1)) / 2 ** n
    return x, y, min(1.0, 2 * tail)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = defaultdict(dict)
    for path in sorted(args.runs.glob("*.jsonl")):
        match = NAME.search(path.name)
        if match:
            runs[(match["model"], match["set"])][int(match["seed"])] = read_jsonl(path)
    summary = {}
    for (model, name), by_seed in sorted(runs.items()):
        per_seed = {seed: counts(rows) for seed, rows in sorted(by_seed.items())}
        metrics = next(iter(per_seed.values())).keys()
        summary[f"{model}/{name}"] = {
            "per_seed": per_seed,
            "mean": {m: round(sum(c[m] for c in per_seed.values()) / len(per_seed), 1) for m in metrics},
            "range": {m: [min(c[m] for c in per_seed.values()), max(c[m] for c in per_seed.values())] for m in metrics},
        }
    tests = {}
    for (model, name), by_seed in runs.items():
        if model != "dpo" or ("sft", name) not in runs:
            continue
        for seed, rows in by_seed.items():
            sft = {r["id"]: r for r in runs[("sft", name)][seed] if r["kind"] == "repair"}
            dpo = {r["id"]: r for r in rows if r["kind"] == "repair"}
            keys = sorted(dpo)
            x, y, p = mcnemar([dpo[k]["accepted"] for k in keys], [sft[k]["accepted"] for k in keys])
            tests[f"{name}-s{seed}"] = {"only_dpo_right": x, "only_sft_right": y, "p": round(p, 4)}
    summary["mcnemar_dpo_vs_sft_corrections"] = dict(sorted(tests.items()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for key, value in summary.items():
        if key.startswith("mcnemar"):
            print(key, json.dumps(value))
        else:
            print(key, json.dumps(value["mean"]), "range accepted", value["range"]["accepted"])


if __name__ == "__main__":
    main()
