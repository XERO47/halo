"""Reads the Ink2TeX pilot splits and builds what the GPU side sees: training rows, and evaluation prompts that hold
only the system and user turns. Gold answers and metadata stay on the scoring side."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ink2tex.latex_eval import LAYOUTS

SPLITS = ("train", "validation", "test")


def read_split(data_dir: str | Path, split: str, subset: str = "pilot") -> tuple[list[dict], list[dict]]:
    """Rows (``id`` plus ``messages``) and their metadata, aligned by position. ``subset`` is the folder: ``pilot``,
    or ``full`` for v2, whose ids carry a ``full-`` prefix so both can be predicted in one batch."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    pilot = Path(data_dir) / subset
    prefix = "" if subset == "pilot" else f"{subset}-"
    rows, meta = [], []
    with (
        (pilot / f"{split}.jsonl").open(encoding="utf-8") as data,
        (pilot / f"{split}.meta.jsonl").open(encoding="utf-8") as info,
    ):
        for index, (line, ref) in enumerate(zip(data, info, strict=True)):
            rows.append({"id": f"{prefix}{split}-{index:05d}", "messages": json.loads(line)["messages"]})
            meta.append(json.loads(ref))
    return rows, meta


def prompt_items(rows: list[dict]) -> list[dict]:
    """Evaluation inputs: the id and the turns before the gold answer, nothing else."""
    items = []
    for row in rows:
        if row["messages"][-1]["role"] != "assistant":
            raise ValueError(f"{row['id']} does not end on the gold assistant turn")
        items.append({"id": row["id"], "messages": row["messages"][:-1]})
    return items


def few_shot_items(
    items: list[dict], train_rows: list[dict], train_meta: list[dict], bundle: str = "train-0000"
) -> list[dict]:
    """``items`` with one training bundle's six layouts inserted, in ``LAYOUTS`` order, as worked user/assistant
    turns after the system prompt."""
    shots = {m["layout"]: r["messages"] for r, m in zip(train_rows, train_meta, strict=True) if m["bundle"] == bundle}
    if set(shots) != set(LAYOUTS):
        raise ValueError(f"bundle {bundle} has layouts {sorted(shots)}, expected all of {LAYOUTS}")
    turns = [turn for layout in LAYOUTS for turn in shots[layout][1:]]
    return [{"id": i["id"], "messages": [i["messages"][0], *turns, *i["messages"][1:]]} for i in items]


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
