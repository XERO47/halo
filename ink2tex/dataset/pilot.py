"""Create a private, reproducible pilot using isolated digit strokes from UCI."""

import gzip
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
SIZES = {"train": 1680, "validation": 100, "test": 100}
LAYOUTS = ("integer", "power", "fraction", "minus", "plus", "times")
SYSTEM = (
    "Transcribe pen strokes as LaTeX. Coordinates are x,y on a 64 by 64 "
    "grid with origin at the top left. A slash marks a pen lift. "
    "Return only the expression. Use braces for exponents and fractions "
    "and a space after \\times. Preserve the written digits."
)


def simplify(points):
    """Match the Ink Lab sketchpad's polyline simplification."""
    if len(points) <= 2:
        return points
    x, y = points[0]
    dx, dy = points[-1][0] - x, points[-1][1] - y
    denom = dx * dx + dy * dy or 1
    best, pivot = 0.65, None
    for i in range(1, len(points) - 1):
        u, v = points[i]
        pos = min(1, max(0, ((u - x) * dx + (v - y) * dy) / denom))
        dist = math.hypot(u - x - pos * dx, v - y - pos * dy)
        if dist > best:
            best, pivot = dist, i
    if pivot is None:
        return [points[0], points[-1]]
    return simplify(points[: pivot + 1])[:-1] + simplify(points[pivot:])


def bounds(paths):
    xs, ys = zip(*itertools.chain.from_iterable(paths), strict=False)
    return min(xs), min(ys), max(xs), max(ys)


def encode(paths):
    """Keep the expression's aspect ratio and relative placement of strokes."""
    left, top, right, bottom = bounds(paths)
    scale = 63 / max(right - left, bottom - top, 1)
    result = []
    for path in paths:
        points = []
        for x, y in path:
            u = math.floor(31.5 + (x - (right + left) / 2) * scale + 0.5)
            v = math.floor(31.5 + (y - (bottom + top) / 2) * scale + 0.5)
            assert 0 <= u <= 63 and 0 <= v <= 63
            if not points or points[-1] != (u, v):
                points.append((u, v))
        result.append(" ".join(f"{u},{v}" for u, v in simplify(points)))
    return " / ".join(result)


def move(paths, x, y, scale=1):
    return [[(u * scale + x, v * scale + y) for u, v in path] for path in paths]


def digit_pool():
    writers = defaultdict(lambda: defaultdict(list))
    splits = {}
    with gzip.open(ROOT / "glyphs.jsonl.gz", "rt", encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["label"] not in "0123456789":
                continue
            paths = row["strokes"]
            x, y, end_x, end_y = bounds(paths)
            height = end_y - y
            if height < 10 or (end_x - x) > 1.45 * height:
                continue
            normalized = move(paths, -x / height, -y / height, 1 / height)
            writer = row["writer"]
            writers[writer][row["label"]].append((row["id"], normalized))
            splits[writer] = row["official_split"]
    assert all(len(digits) == 10 for digits in writers.values())
    partitions = defaultdict(list)
    for source in ("uji2", "pen"):
        train = sorted(w for w in writers if w.startswith(source + "_") and splits[w] == "train")
        valid_size = 4 if source == "uji2" else 3
        partitions["validation"].extend(train[-valid_size:])
        partitions["train"].extend(train[:-valid_size])
        partitions["test"].extend(sorted(w for w in writers if w.startswith(source + "_") and splits[w] == "test"))
    return writers, partitions


def operand(glyphs, rng):
    result = []
    x = 0.0
    for _, paths in glyphs:
        stroke = move(paths, x, rng.uniform(-0.055, 0.055), rng.uniform(0.92, 1.05))
        result.extend(stroke)
        x = bounds(stroke)[2] + rng.uniform(0.12, 0.27)
    return result, bounds(result)[2]


def bar(x1, y1, x2, y2, rng):
    points = [(x1, y1), ((x1 + x2) / 2 + rng.uniform(-0.03, 0.03), (y1 + y2) / 2 + rng.uniform(-0.03, 0.03)), (x2, y2)]
    return points if rng.random() > 0.12 else points[::-1]


def compose(layout, a, b, left, right, rng):
    first, w1 = left
    second, w2 = right
    gap = rng.uniform(0.15, 0.31)
    if layout == "integer":
        return first + move(second, w1 + gap, 0), a + b
    if layout == "power":
        power = move(second, w1 + gap * 0.55, rng.uniform(-0.52, -0.32), rng.uniform(0.48, 0.68))
        return first + power, a + "^{" + b + "}"
    if layout == "fraction":
        width = max(w1, w2) + 2 * gap
        top = move(first, (width - w1) / 2, 0)
        line = bar(0, 1 + gap, width, 1 + gap + rng.uniform(-0.05, 0.05), rng)
        bottom = move(second, (width - w2) / 2, 1 + 2 * gap)
        paths = top + [line] + bottom if rng.random() < 0.8 else top + bottom + [line]
        return paths, r"\frac{" + a + "}{" + b + "}"
    length = rng.uniform(0.48, 0.74)
    start = w1 + gap
    end = start + length
    mid = (start + end) / 2
    center = rng.uniform(0.44, 0.56)
    hi, low = center - length / 2, center + length / 2
    if layout == "times":
        operator = r"\times "
        marks = [bar(start, hi, end, low, rng), bar(start, low, end, hi, rng)]
    else:
        operator = "-" if layout == "minus" else "+"
        marks = [bar(start, center, end, center + rng.uniform(-0.05, 0.05), rng)]
        if layout == "plus":
            marks.append(bar(mid, hi, mid + rng.uniform(-0.05, 0.05), low, rng))
    rng.shuffle(marks)
    return first + marks + move(second, end + gap, 0), a + operator + b


def split_bundles(rng):
    # All placements and renderings of a given digit string stay in one split.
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
        for name, pool in zip(SIZES, (strings[:stop], strings[stop:cut], strings[cut:]), strict=False):
            partitions[name].append(pool)
    for name, size in SIZES.items():
        pairs = [rng.choice(buckets[rng.choice(rng.choice(partitions[name]))]) for _ in range(size)]
        yield name, pairs


def as_json(data):
    return json.dumps(data, separators=(",", ":")) + "\n"


def main():
    rng = Random(20261213)
    writers, partitions = digit_pool()
    output = ROOT / "pilot"
    output.mkdir(exist_ok=True)
    known_inputs = set()
    seen_targets = set()
    for split, pairs in split_bundles(rng):
        rows = []
        available = partitions[split]
        schedule = []
        while len(schedule) < len(pairs):
            schedule.extend(rng.sample(available, len(available)))
        for index, (a, b) in enumerate(pairs):
            writer = schedule[index]
            glyphs = []
            for digit in a + b:
                options = writers[writer][digit]
                unused = [g for g in options if g not in glyphs]
                glyphs.append(rng.choice(unused or options))
            left = operand(glyphs[: len(a)], rng)
            right = operand(glyphs[len(a) :], rng)
            for layout in LAYOUTS:
                paths, target = compose(layout, a, b, left, right, rng)
                model_input = encode(paths)
                assert model_input not in known_inputs, "Duplicate coordinate sequence"
                assert target not in seen_targets, "Shared LaTeX target between splits"
                known_inputs.add(model_input)
                record = {
                    "bundle": f"{split}-{index:04d}",
                    "writer": writer,
                    "source_ids": [g[0] for g in glyphs],
                    "layout": layout,
                }
                messages = [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": model_input},
                    {"role": "assistant", "content": target},
                ]
                rows.append((record, messages))
        rng.shuffle(rows)
        seen_targets.update(m[-1]["content"] for _, m in rows)
        with (
            (output / f"{split}.jsonl").open("w", encoding="utf8", newline="\n") as data,
            (output / f"{split}.meta.jsonl").open("w", encoding="utf8", newline="\n") as meta,
        ):
            for record, messages in rows:
                data.write(as_json({"messages": messages}))
                meta.write(as_json(record))
        print(split, len(rows), "rows,", len({r["writer"] for r, m in rows}), "writers")


if __name__ == "__main__":
    main()
