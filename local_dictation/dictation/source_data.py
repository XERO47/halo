"""Fetch text-only review candidates from DisfluencySpeech training metadata."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from .corpus import normalize, write_jsonl

DATASET = "amaai-lab/DisfluencySpeech"
ROWS_URL = "https://datasets-server.huggingface.co/rows"


def fetch(limit):
    candidates = []
    for offset in range(0, limit, 100):
        query = urlencode({
            "dataset": DATASET, "config": "default", "split": "train",
            "offset": offset, "length": min(100, limit - offset),
        })
        with urlopen(f"{ROWS_URL}?{query}", timeout=45) as response:
            page = json.load(response)
        for item in page["rows"]:
            row = item["row"]
            # A is a verbatim reference, not the output of an ASR system.
            # C is a candidate cleanup, not an independently confirmed final intent.
            raw = row["transcript_a"]
            proposed = row["transcript_c"]
            candidates.append({
                "source": DATASET, "source_split": "train",
                "source_row": item["row_idx"], "origin": "reenacted_single_speaker",
                "verbatim": raw, "filler_cleaned": row["transcript_b"],
                "proposed_target": proposed, "annotation": row["transcript_annotated"],
                "has_additional_restart_edit": normalize(row["transcript_b"]) != normalize(proposed),
                "changed": normalize(raw) != normalize(proposed),
                "review_status": "pending",
            })
    return candidates


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--limit", type=int, default=100)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if not 1 <= args.limit <= 4500:
        cli.error("--limit must be between 1 and 4500")
    rows = fetch(args.limit)
    write_jsonl(args.out, rows)
    changed = sum(row["changed"] for row in rows)
    restarts = sum(row["has_additional_restart_edit"] for row in rows)
    print(f"{len(rows)} review candidates, {changed} changed, {restarts} with additional restart edits.")
    print("Audio was not fetched. Review these candidates before training.")


if __name__ == "__main__":
    main()
