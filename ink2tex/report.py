"""Score prediction files against a split's gold answers and write the reports.

  python -m ink2tex.report --data <unpacked ink2tex-data> --split validation ink2tex/runs/stage-a/*.validation*.json

Each prediction file maps row id to raw completion. Writes <file>.report.json and <file>.rows.jsonl beside it, and
a comparison table of the files given on stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ink2tex.latex_eval import LAYOUTS, evaluate, paired_bootstrap
from ink2tex.pilot_data import read_split


def score_file(path: Path, rows: list[dict], meta: list[dict]) -> dict:
    predictions = json.loads(path.read_text(encoding="utf-8"))
    missing = [r["id"] for r in rows if r["id"] not in predictions]
    if missing:
        raise ValueError(f"{path} lacks {len(missing)} ids, first {missing[:3]}")
    result = evaluate(predictions, rows, meta)
    stem = path.parent / path.stem
    Path(f"{stem}.report.json").write_text(json.dumps(result["report"], indent=2), encoding="utf-8")
    Path(f"{stem}.rows.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result["rows"]), encoding="utf-8"
    )
    return result


def _table(results: dict[str, dict]) -> str:
    head = ["model", "exact", "95% CI", "raw", "CER", "digits", "layout", "well-formed", "bundles"] + list(LAYOUTS)
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, result in results.items():
        r = result["report"]
        o = r["overall"]
        low, high = r["exact_ci95_bundle_bootstrap"]
        cells = [
            name,
            f"{o['exact']:.3f}",
            f"{low:.3f}-{high:.3f}",
            f"{o['raw_exact']:.3f}",
            f"{o['cer']:.3f}",
            f"{o['digit_accuracy']:.3f}",
            f"{o['layout_accuracy']:.3f}",
            f"{o['well_formed']:.3f}",
            f"{r['full_bundle_accuracy']:.3f}",
        ]
        cells += [f"{r['by_layout'][k]['exact']:.3f}" for k in LAYOUTS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="paired bootstrap of B minus A")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args(argv)
    rows, meta = read_split(args.data, args.split)
    results = {path.stem: score_file(path, rows, meta) for path in args.files}
    sys.stdout.write(_table(results) + "\n")
    if args.compare:
        a, b = (results[Path(name).stem]["rows"] for name in args.compare)
        sys.stdout.write(json.dumps(paired_bootstrap(a, b), indent=2) + "\n")


if __name__ == "__main__":
    main()
