"""Ink2TeX v2 ("full"): every eligible training digit, plus UJI's real handwritten math symbols.

Writers and digit strings keep the pilot's partitions exactly, so a v2 model can be scored on the pilot's
validation and test files. Train covers each eligible digit of every training writer about PASSES times in the six
pilot layouts. UJI writers also get symbol groups: seven layouts whose symbol strokes (. < > : % ( ) -) are that
writer's own ink; only the plus inside the parentheses is drawn. Validation and test hold symbol groups only.
"""

import gzip
import json
import math
import statistics
from collections import defaultdict
from random import Random

from pilot import LAYOUTS, ROOT, SYSTEM, as_json, bounds, compose, digit_pool, encode, move, operand

PASSES = 2
MIN_GROUPS = 27
SYMBOL_GROUPS = {"train": 15, "validation": 13, "test": 3}
SYMBOL_LAYOUTS = ("decimal", "less", "greater", "ratio", "percent", "paren", "minus_ink")
SYMBOLS = ".<>:%()-"
# Size limits relative to digit height (max of width and height), and the vertical centre on the digit band.
SIZE = {".": (0.06, 0.22), ":": (0.35, 0.85), "-": (0.3, 0.85), "<": (0.4, 0.9), ">": (0.4, 0.9)}
CENTRE = {".": 0.92, ":": 0.55, "-": 0.5, "<": 0.5, ">": 0.5}


def string_partitions():
    """The pilot's split of digit strings, reproduced draw for draw from its seed."""
    rng = Random(20261213)
    buckets = defaultdict(list)
    for a in range(1, 100):
        for b in range(1, 100):
            buckets[str(a) + str(b)].append((str(a), str(b)))
    partitions = defaultdict(list)
    for length in (2, 3, 4):
        strings = [s for s in buckets if len(s) == length]
        rng.shuffle(strings)
        stop = int(len(strings) * 0.8)
        cut = (len(strings) + stop) // 2
        for name, pool in zip(
            ("train", "validation", "test"), (strings[:stop], strings[stop:cut], strings[cut:]), strict=True
        ):
            partitions[name].append(pool)
    return buckets, partitions


def symbol_pool():
    """Per UJI writer: its median raw digit height and its raw symbol strokes."""
    heights = defaultdict(list)
    symbols = defaultdict(lambda: defaultdict(list))
    with gzip.open(ROOT / "glyphs.jsonl.gz", "rt", encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["source"] != "uji2":
                continue
            if row["label"] in "0123456789":
                _, top, _, bottom = bounds(row["strokes"])
                heights[row["writer"]].append(bottom - top)
            elif row["label"] in SYMBOLS:
                symbols[row["writer"]][row["label"]].append((row["id"], row["strokes"]))
    return {w: statistics.median(h) for w, h in heights.items()}, symbols


def place(label, paths, height, rng):
    """A symbol's strokes in digit units: scaled with the writer's digit height, clamped to a plausible size,
    centred on its usual vertical position. Parentheses and percent are sized to the digit band directly."""
    left, top, right, bottom = bounds(paths)
    w, h = right - left, bottom - top
    if label in "()%":
        scale = (rng.uniform(1.15, 1.35) if label in "()" else rng.uniform(0.8, 1.05)) / max(h, 1)
        centre = 0.5
    else:
        scale = 1 / height
        size = max(w, h) * scale
        lo, hi = SIZE[label]
        if size > 0 and not lo <= size <= hi:
            scale *= min(max(size, lo), hi) / size
        centre = CENTRE[label] + rng.uniform(-0.04, 0.04)
    moved = move(paths, -left * scale, -top * scale, scale)
    return move(moved, 0, centre - h * scale / 2)


def after(paths, x, gap):
    """``paths`` shifted to start ``gap`` right of ``x``; returns them and their right edge."""
    left = bounds(paths)[0]
    shifted = move(paths, x + gap - left, 0)
    return shifted, bounds(shifted)[2]


def compose_symbol(layout, a, b, left, right, ink, rng):
    first, w1 = left
    second, _ = right
    gap = rng.uniform(0.12, 0.25)
    if layout == "percent":
        joined, _ = compose("integer", a, b, left, right, rng)
        sign, _ = after(ink["%"], bounds(joined)[2], gap)
        return joined + sign, a + b + r"\%"
    if layout == "paren":
        inner, target = compose("plus", a, b, left, right, rng)
        opening = ink["("]
        inner = move(inner, bounds(opening)[2] + gap - bounds(inner)[0], 0)
        closing, _ = after(ink[")"], bounds(inner)[2], gap)
        return opening + inner + closing, "(" + target + ")"
    label, operator = {
        "decimal": (".", "."),
        "less": ("<", "<"),
        "greater": (">", ">"),
        "ratio": (":", ":"),
        "minus_ink": ("-", "-"),
    }[layout]
    mark, end = after(ink[label], w1, gap * (0.6 if label == "." else 1))
    return first + mark + move(second, end + gap, 0), a + operator + b


def main():
    rng = Random(20261214)
    writers, partitions = digit_pool()
    buckets, strings = string_partitions()
    heights, symbols = symbol_pool()
    output = ROOT / "full"
    output.mkdir(exist_ok=True)
    known_inputs = set()
    targets = {}

    def pair(split):
        return rng.choice(buckets[rng.choice(rng.choice(strings[split]))])

    def decks(writer):
        return {d: [] for d in writers[writer]}

    def draw(writer, deck, digits):
        glyphs = []
        for digit in digits:
            if not deck[digit]:
                deck[digit] = rng.sample(writers[writer][digit], len(writers[writer][digit]))
            pick = next((g for g in deck[digit] if g not in glyphs), deck[digit][0])
            deck[digit].remove(pick)
            glyphs.append(pick)
        return glyphs

    def emit(rows, split, bundle, writer, glyphs, extra_ids, layout, paths, target):
        model_input = encode(paths)
        assert model_input not in known_inputs, "Duplicate coordinate sequence"
        assert targets.setdefault(target, split) == split, "Shared LaTeX target between splits"
        known_inputs.add(model_input)
        record = {
            "bundle": bundle,
            "writer": writer,
            "source_ids": [g[0] for g in glyphs] + extra_ids,
            "layout": layout,
        }
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": model_input},
            {"role": "assistant", "content": target},
        ]
        rows.append((record, messages))

    for split in ("train", "validation", "test"):
        rows = []
        index = 0
        for writer in sorted(partitions[split]):
            deck = decks(writer)
            if split == "train":
                glyph_count = sum(len(v) for v in writers[writer].values())
                for _ in range(max(MIN_GROUPS, math.ceil(PASSES * glyph_count / 3))):
                    a, b = pair(split)
                    glyphs = draw(writer, deck, a + b)
                    left, right = operand(glyphs[: len(a)], rng), operand(glyphs[len(a) :], rng)
                    for layout in LAYOUTS:
                        paths, target = compose(layout, a, b, left, right, rng)
                        emit(rows, split, f"{split}-{index:05d}", writer, glyphs, [], layout, paths, target)
                    index += 1
            if not writer.startswith("uji2_"):
                continue
            for _ in range(SYMBOL_GROUPS[split]):
                a, b = pair(split)
                glyphs = draw(writer, deck, a + b)
                left, right = operand(glyphs[: len(a)], rng), operand(glyphs[len(a) :], rng)
                for layout in SYMBOL_LAYOUTS:
                    chosen = {s: rng.choice(symbols[writer][s]) for s in SYMBOLS}
                    ink = {s: place(s, paths, heights[writer], rng) for s, (_, paths) in chosen.items()}
                    paths, target = compose_symbol(layout, a, b, left, right, ink, rng)
                    used = sorted({i for s, (i, _) in chosen.items() if s in _symbols_of(layout)})
                    emit(rows, split, f"{split}-{index:05d}", writer, glyphs, used, layout, paths, target)
                index += 1
        rng.shuffle(rows)
        with (
            (output / f"{split}.jsonl").open("w", encoding="utf8", newline="\n") as data,
            (output / f"{split}.meta.jsonl").open("w", encoding="utf8", newline="\n") as meta,
        ):
            for record, messages in rows:
                data.write(as_json({"messages": messages}))
                meta.write(as_json(record))
        print(split, len(rows), "rows,", index, "groups,", len({r["writer"] for r, _ in rows}), "writers")


def _symbols_of(layout):
    return {
        "decimal": ".",
        "less": "<",
        "greater": ">",
        "ratio": ":",
        "percent": "%",
        "paren": "()",
        "minus_ink": "-",
    }[layout]


if __name__ == "__main__":
    main()
