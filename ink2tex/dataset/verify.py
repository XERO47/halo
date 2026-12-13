"""Check the offline pack's source references, coordinates and split boundaries."""

import gzip
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent
with gzip.open(ROOT / "glyphs.jsonl.gz", "rt", encoding="utf8") as source:
    glyphs = {g["id"]: g for g in map(json.loads, source)}
assert len(glyphs) == 22632
audit = {}
for split, n, writer_count in [("train", 10080, 63), ("validation", 600, 7), ("test", 600, 34)]:
    seen = defaultdict(set)
    bundles = defaultdict(set)
    counts = Counter()
    data = ROOT / "pilot" / (split + ".jsonl")
    meta = ROOT / "pilot" / (split + ".meta.jsonl")
    with data.open() as examples, meta.open() as provenance:
        for line, info in zip(examples, provenance, strict=True):
            msgs = json.loads(line)["messages"]
            ref = json.loads(info)
            assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
            text, gold = msgs[1]["content"], msgs[2]["content"]
            assert re.fullmatch(r"\d+,\d+(?: (?:/ )?\d+,\d+)*", text)
            assert all(0 <= int(v) < 64 for v in re.findall(r"\d+", text))
            original = [glyphs[i] for i in ref["source_ids"]]
            digits = "".join(g["label"] for g in original)
            assert digits == re.sub(r"[^0-9]", "", gold)
            assert all(g["writer"] == ref["writer"] for g in original)
            assert all((g["official_split"] == "test") == (split == "test") for g in original)
            for g in original:
                seen["paths"].add(sha256(str(g["strokes"]).encode()).digest())
            seen["writer"].add(ref["writer"])
            seen["source"].update(ref["source_ids"])
            seen["inputs"].add(text)
            seen["targets"].add(gold)
            seen["digit_sequences"].add(digits)
            bundles[ref["bundle"], tuple(ref["source_ids"])].add(ref["layout"])
            counts[ref["layout"]] += 1
    wanted = {"integer", "power", "fraction", "minus", "plus", "times"}
    assert len(bundles) == n // 6 and all(items == wanted for items in bundles.values())
    assert all(counts[key] == n // 6 for key in wanted)
    assert sum(counts.values()) == len(seen["inputs"]) == n
    assert len(seen["writer"]) == writer_count
    print(split, {name: len(values) for name, values in seen.items()})
    audit[split] = seen
for a, b in combinations(audit, 2):
    for name, items in audit[a].items():
        if items & audit[b][name]:
            raise ValueError(f"Overlap between {a} and {b} for {name}")
print("No exact cross-split overlap in any checked field.")
