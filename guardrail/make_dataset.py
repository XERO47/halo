"""Generate the guardrail dataset: deterministic counterfactual pairs in three languages.

Every pair contributes an allow twin and a flag twin, each rendered in every
language, and both twins land in one split. Split blocks are contiguous in pair
order, so raising pair counts later keeps earlier assignments stable. The output
holds one canonical records file and per-split SFT-ready chat rows.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from guardrail.export_rows import sft_row
from guardrail.facts import HELDOUT_FACTORIES, TRAIN_AXES, TRAIN_FACTORIES
from guardrail.render import LANGUAGES, render_case
from guardrail.splits import assign_template_slot

DEFAULT_TRAIN_PAIRS_PER_FAMILY = 75
DEFAULT_VAL_PAIRS_PER_FAMILY = 10
DEFAULT_TEST_PAIRS_PER_FAMILY = 15


def _family_plan(spec: str, n_train: int, n_val: int, n_test: int) -> dict:
    return {"spec": spec, "n_train": n_train, "n_val": n_val, "n_test": n_test}


def _family_cases(family: str, factory, n_train: int, n_val: int, n_test: int,
                  family_group: str, train_axes: tuple[str, ...] = ("base",)) -> list[dict]:
    """Every pair, twin and language of one family, ordered and split-tagged.

    Train, val and test are separate pair sequences: pair i of each split uses
    its own index i, so changing one count never shifts another's split. Train
    pair i takes axis train_axes[i % len]; val and test pairs are always "base"."""
    cases = []
    for split, n_pairs in (("train", n_train), ("val", n_val), ("test", n_test)):
        slot = assign_template_slot(split)
        for i in range(n_pairs):
            axis = train_axes[i % len(train_axes)] if split == "train" else "base"
            for side, side_label in ((0, "allow"), (1, "flag")):
                for lang in LANGUAGES:
                    rng = random.Random(f"facts:{family}:{split}:{i}:{side}:{slot}")
                    facts = factory(rng, i * 2 + side, axis)
                    case_seed = f"{family}:{split}:{i}:{side}:{slot}:{lang}"
                    case = render_case(facts, case_seed, lang)
                    case.update({
                        "pair_id": f"{family}-{split}-{i:04d}",
                        "case_id": f"{family}-{split}-{i:04d}-{side_label}-{lang}",
                        "split": split,
                        "template_slot": slot,
                        "family_group": family_group,
                        "provenance": {"generator": "guardrail", "seed": case_seed},
                    })
                    cases.append(case)
    return cases


def build_corpus(args: argparse.Namespace) -> list[dict]:
    """All cases across families and splits. Trained families carry train/val/
    test pairs; held-out families contribute only val/test pairs."""
    cases = []
    cases += _family_cases_chain(TRAIN_FACTORIES, "trained", args, heldout=False)
    cases += _family_cases_chain(HELDOUT_FACTORIES, "heldout", args, heldout=True)
    return cases


def _family_cases_chain(factories: dict, family_group: str, args: argparse.Namespace,
                        heldout: bool) -> list[dict]:
    out: list[dict] = []
    for family, factory in factories.items():
        out += _family_cases(
            family,
            factory,
            n_train=0 if heldout else args.train_pairs_per_family,
            n_val=args.val_pairs_per_family,
            n_test=args.heldout_test_pairs_per_family if heldout else args.test_pairs_per_family,
            family_group=family_group,
            train_axes=TRAIN_AXES.get(family, ("base",)) if getattr(args, "train_axes", "base") == "all" else ("base",),
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/guardrail"))
    parser.add_argument("--train-pairs-per-family", type=int, default=DEFAULT_TRAIN_PAIRS_PER_FAMILY)
    parser.add_argument("--val-pairs-per-family", type=int, default=DEFAULT_VAL_PAIRS_PER_FAMILY)
    parser.add_argument("--test-pairs-per-family", type=int, default=DEFAULT_TEST_PAIRS_PER_FAMILY)
    parser.add_argument("--heldout-test-pairs-per-family", type=int, default=DEFAULT_TEST_PAIRS_PER_FAMILY)
    parser.add_argument("--train-axes", choices=("base", "all"), default="base",
                        help="base: one decisive fact per family (run 1); all: add the "
                             "validity/purpose/approver/granter/status/coverage axes to train only")
    parser.add_argument("--target", choices=("verdict_first", "reason_first"), default="verdict_first",
                        help="assistant target: verdict JSON (run 1) or reason-first comparison + verdict")
    parser.add_argument("--smoke", action="store_true", help="2 train pairs/family + 1 heldout test pair")
    args = parser.parse_args()

    if args.smoke:
        args.train_pairs_per_family = 2
        args.val_pairs_per_family = 0
        args.test_pairs_per_family = 0
        args.heldout_test_pairs_per_family = 1

    cases = build_corpus(args)

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    canonical = out / "cases.jsonl"
    with canonical.open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(case, ensure_ascii=False) + "\n")

    for split in ("train", "val", "test"):
        split_cases = [c for c in cases if c["split"] == split]
        rows = [sft_row(c, args.target) for c in split_cases]
        rows.sort(key=lambda r: (r["family"], r["language"], r["pair_id"]))
        path = out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = Counter((c["split"], c["language"], c["gold_verdict"]) for c in cases)
    print(json.dumps({
        "cases": len(cases),
        "by_split": dict(Counter(c["split"] for c in cases)),
        "verdict_balance": {
            split: dict(Counter(c["gold_verdict"] for c in cases if c["split"] == split))
            for split in ("train", "val", "test")
        },
        "languages": dict(Counter(c["language"] for c in cases)),
        "train_axes": {f"{f}/{a}": n for (f, a), n in sorted(Counter((c["family"], c["axis"]) for c in cases if c["split"] == "train").items())},
        "sample_counts": {str(k): v for k, v in sorted(counts.items())[:8]},
    }, indent=2))


if __name__ == "__main__":
    main()
