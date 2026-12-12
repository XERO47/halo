"""Train-versus-evaluation overlap audit for every file a model was trained on and both test sets.

Checks exact transcript and target duplicates after normalization, nearest-neighbour word-set
Jaccard similarity of transcripts, shared scenario families, and whether any correction phrase
held out for a test set occurs in a training transcript. Run from the local_dictation folder:

  python -m dictation.overlap_audit --out results/overlap
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from .corpus import normalize, read_jsonl
from .dpo_gen import TEST2_MARKERS
from .llm_gen import TEST_MARKERS

TRAIN_FILES = ("data/seed.jsonl", "data/llm/sft_train.jsonl", "data/llm/grpo_prompts_train.jsonl",
               "data/llm/rl_prompts_train.jsonl", "data/llm/dpo_prompts_train.jsonl")
EVAL_SETS = {"test": ("data/llm/test.jsonl", "data/seed.jsonl"), "test2": ("data/llm/test2.jsonl",)}
WORD = re.compile(r"[a-z0-9']+")


def _words(text: str) -> frozenset[str]:
    return frozenset(WORD.findall(text.lower()))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def _phrase(marker: str) -> re.Pattern:
    return re.compile(r"\b" + re.escape(marker) + r"\b", re.I)


def audit_set(name: str, cases: list[dict], train: list[dict], markers: list[str]) -> dict:
    train_raw = {tuple(normalize(r["raw"])): r["id"] for r in train}
    train_target = {tuple(normalize(r["target"])): r["id"] for r in train}
    train_words = [(_words(r["raw"]), r["id"]) for r in train]
    train_families = {r["family"] for r in train}
    nearest = []
    for case in cases:
        words = _words(case["raw"])
        score, match = max(((_jaccard(words, w), key) for w, key in train_words), key=lambda x: x[0])
        nearest.append({"id": case["id"], "nearest_train": match, "jaccard": round(score, 3), "raw": case["raw"]})
    values = sorted(n["jaccard"] for n in nearest)
    phrase_hits = Counter()
    for marker in markers:
        pattern = _phrase(marker)
        phrase_hits[marker] = sum(bool(pattern.search(r["raw"])) for r in train)
    return {
        "set": name,
        "cases": len(cases),
        "exact_transcript_in_train": sorted(c["id"] for c in cases if tuple(normalize(c["raw"])) in train_raw),
        "exact_target_in_train": sorted(c["id"] for c in cases if tuple(normalize(c["target"])) in train_target),
        "families_shared_with_train": sorted({c["family"] for c in cases} & train_families),
        "nearest_jaccard": {"median": statistics.median(values), "p90": values[int(0.9 * (len(values) - 1))],
                            "max": values[-1], "at_least_0.8": sum(v >= 0.8 for v in values),
                            "at_least_0.6": sum(v >= 0.6 for v in values)},
        "held_out_phrases_in_train_transcripts": dict(phrase_hits),
        "closest_20": sorted(nearest, key=lambda n: -n["jaccard"])[:20],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train = [r for path in TRAIN_FILES for r in read_jsonl(path) if r["split"] == "train"]
    markers = {"test": TEST_MARKERS, "test2": TEST2_MARKERS}
    report = {"train_rows": len(train), "train_files": list(TRAIN_FILES)}
    for name, paths in EVAL_SETS.items():
        cases = [r for path in paths for r in read_jsonl(path) if r["split"] == "test"]
        report[name] = audit_set(name, cases, train, markers[name])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "overlap.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for name in EVAL_SETS:
        r = report[name]
        print(json.dumps({"set": name, "cases": r["cases"], "exact_transcript": len(r["exact_transcript_in_train"]),
                          "exact_target": len(r["exact_target_in_train"]),
                          "shared_families": len(r["families_shared_with_train"]), **r["nearest_jaccard"],
                          "held_out_phrase_hits": sum(r["held_out_phrases_in_train_transcripts"].values())}))


if __name__ == "__main__":
    main()
