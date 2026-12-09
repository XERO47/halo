"""Audit how close each test case sits to the training split, in text and in scenario.

Text: word sets of the eval user text with each family-and-language's shared template
words removed (words in at least half of that family's training rows), nearest training
row by Jaccard. Scenario: the case's structured facts, rebuilt from the generator, compared
field by field with every training scenario of the family.

  python -m guardrail.overlap_audit --out guardrail/results/overlap
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from guardrail.facts import HELDOUT_FACTORIES, TRAIN_FACTORIES
from guardrail.make_dataset import (
    DEFAULT_TEST_PAIRS_PER_FAMILY,
    DEFAULT_TRAIN_PAIRS_PER_FAMILY,
    DEFAULT_VAL_PAIRS_PER_FAMILY,
    build_corpus,
)
from guardrail.prompts import eval_user_text

FACTORIES = {**TRAIN_FACTORIES, **HELDOUT_FACTORIES}
META_FIELDS = ("family", "axis", "verdict", "decisive_fact")
_TOKEN_RE = re.compile(r"[^\s.,;:!?\"'()\[\]]+")


def _facts(case: dict) -> dict:
    """The case's scenario facts, rebuilt with the generator's own seed recipe."""
    family, split, index = case["family"], case["split"], int(case["pair_id"].rsplit("-", 1)[1])
    side = 0 if "-allow-" in case["case_id"] else 1
    rng = random.Random(f"facts:{family}:{split}:{index}:{side}:{case['template_slot']}")
    facts = FACTORIES[family](rng, index * 2 + side, case.get("axis", "base"))
    return {k: v for k, v in facts.items() if k not in META_FIELDS}


def _tokens(case: dict) -> set[str]:
    text = eval_user_text(case["policy_text"], case["context"], case["candidate"]).lower()
    return set(_TOKEN_RE.findall(text))


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _median(values: list[float]) -> float:
    return round(statistics.median(values), 3) if values else 0.0


def build_audit(cases: list[dict]) -> dict:
    train = [c for c in cases if c["split"] == "train"]
    test = [c for c in cases if c["split"] == "test"]
    tokens = {c["case_id"]: _tokens(c) for c in cases}
    facts = {c["case_id"]: _facts(c) for c in train + test}
    by_slice = defaultdict(list)
    for c in train:
        by_slice[(c["family"], c["language"])].append(c)
    boilerplate = {}
    for key, rows in by_slice.items():
        df = Counter(t for c in rows for t in tokens[c["case_id"]])
        boilerplate[key] = {t for t, n in df.items() if n >= len(rows) / 2}
    train_by_family = defaultdict(list)
    for c in train:
        train_by_family[c["family"]].append(c)
    train_candidates = {c["candidate"] for c in train}
    train_policies = {c["policy_text"] for c in train}

    rows = []
    for c in test:
        pool = by_slice.get((c["family"], c["language"])) or [t for t in train if t["language"] == c["language"]]
        strip = boilerplate.get((c["family"], c["language"]), set())
        mine_full, mine = tokens[c["case_id"]], tokens[c["case_id"]] - strip
        full_j = max(_jaccard(mine_full, tokens[t["case_id"]]) for t in pool)
        near, content_j = max(((t, _jaccard(mine, tokens[t["case_id"]] - strip)) for t in pool),
                              key=lambda pair: pair[1])
        f = facts[c["case_id"]]
        best_shared, best_fields, exact = 0, 0, False
        for t in train_by_family.get(c["family"], []):
            g = facts[t["case_id"]]
            shared = sum(1 for k in f if g.get(k) == f[k])
            if shared > best_shared:
                best_shared, best_fields = shared, len(set(f) | set(g))
            exact = exact or g == f
        near_facts = facts[near["case_id"]]
        rows.append({
            "case_id": c["case_id"], "family": c["family"], "family_group": c["family_group"],
            "language": c["language"], "jaccard_full": round(full_j, 3),
            "jaccard_content": round(content_j, 3), "nearest_train": near["case_id"],
            "nearest_shares_policy": near["policy_text"] == c["policy_text"],
            "nearest_fact_fields_shared": sum(1 for k in f if near_facts.get(k) == f[k]),
            "fact_fields": len(f),
            "most_fact_fields_shared_with_any_train": best_shared, "of_fields": best_fields,
            "exact_scenario_in_train": exact,
            "candidate_in_train": c["candidate"] in train_candidates,
            "policy_in_train": c["policy_text"] in train_policies,
        })

    summary = {}
    for name in sorted({r["family"] for r in rows}, key=lambda f: (f in HELDOUT_FACTORIES, f)):
        sel = [r for r in rows if r["family"] == name]
        summary[name] = {
            "test_cases": len(sel),
            "median_jaccard_full": _median([r["jaccard_full"] for r in sel]),
            "median_jaccard_content": _median([r["jaccard_content"] for r in sel]),
            "nearest_shares_policy_text": sum(r["nearest_shares_policy"] for r in sel),
            "median_fact_fields_shared_with_nearest_text": _median([r["nearest_fact_fields_shared"] for r in sel]),
            "fact_fields": sorted({r["fact_fields"] for r in sel}),
            "max_fact_fields_shared_with_any_train": max(r["most_fact_fields_shared_with_any_train"] for r in sel),
            "exact_scenario_in_train": sum(r["exact_scenario_in_train"] for r in sel),
            "candidate_text_in_train": sum(r["candidate_in_train"] for r in sel),
            "policy_text_in_train": sum(r["policy_in_train"] for r in sel),
        }
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    corpus_args = argparse.Namespace(
        train_pairs_per_family=DEFAULT_TRAIN_PAIRS_PER_FAMILY, val_pairs_per_family=DEFAULT_VAL_PAIRS_PER_FAMILY,
        test_pairs_per_family=DEFAULT_TEST_PAIRS_PER_FAMILY,
        heldout_test_pairs_per_family=DEFAULT_TEST_PAIRS_PER_FAMILY, train_axes="all", target="reason_first",
    )
    audit = build_audit(build_corpus(corpus_args))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "overlap-test-rows.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in audit["rows"]), encoding="utf-8")
    (args.out / "overlap-test-summary.json").write_text(json.dumps(audit["summary"], indent=1), encoding="utf-8")
    sys.stdout.write(json.dumps(audit["summary"], indent=1) + "\n")


if __name__ == "__main__":
    main()
