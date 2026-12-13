"""Score a model on an Ink2TeX split: greedy transcription, then the deterministic LaTeX metrics. One GPU.

  python -m ink2tex.evaluate --split test                                     # the base model
  python -m ink2tex.evaluate --split test --model hemlo231/ink2tex-nemotron-mini-4b
  python -m ink2tex.evaluate --split validation --prompt fewshot --data <unpacked ink2tex-data>

--data is a local copy of the dataset or its Hub ID (default). Prints the report as JSON and writes predictions,
per-row scores and the report under --out. --seed is recorded and seeds torch; greedy decoding does not use it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from ink2tex.base_model import BASE_MODEL, BASE_REVISION
from ink2tex.latex_eval import evaluate
from ink2tex.pilot_data import few_shot_items, prompt_items, read_split
from ink2tex.transcribe import load_model, load_tokenizer, transcribe

DATASET = "hemlo231/ink2tex-handwritten-arithmetic"


def _data_dir(data: str) -> str:
    if Path(data).is_dir():
        return data
    return snapshot_download(data, repo_type="dataset", allow_patterns=["pilot/*"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=BASE_MODEL, help="Hub ID or local directory of a full model")
    parser.add_argument("--revision", default=None, help="Hub revision; the base model defaults to its pinned one")
    parser.add_argument("--adapter", default=None, help="LoRA adapter directory or Hub ID to merge into --model")
    parser.add_argument("--data", default=DATASET)
    parser.add_argument("--split", default="test", choices=("validation", "test"))
    parser.add_argument("--prompt", default="zeroshot", choices=("zeroshot", "fewshot"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("ink2tex-eval"))
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)
    revision = args.revision or (BASE_REVISION if args.model == BASE_MODEL else None)
    data_dir = _data_dir(args.data)
    rows, meta = read_split(data_dir, args.split)
    items = prompt_items(rows)
    if args.prompt == "fewshot":
        train, train_meta = read_split(data_dir, "train")
        items = few_shot_items(items, train, train_meta)
    model = load_model(args.model, args.adapter, revision=revision)
    tokenizer = load_tokenizer(args.model, revision=revision)
    predictions = transcribe(model, tokenizer, items, batch=args.batch)
    result = evaluate(predictions, rows, meta)
    report = {
        "model": args.model,
        "revision": revision,
        "adapter": args.adapter,
        "split": args.split,
        "prompt": args.prompt,
        "seed": args.seed,
        **result["report"],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "predictions.json").write_text(json.dumps(predictions, indent=1, ensure_ascii=False), encoding="utf-8")
    (args.out / "rows.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result["rows"]), encoding="utf-8"
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps({k: report[k] for k in ("model", "split", "prompt", "overall")}, indent=2) + "\n")


if __name__ == "__main__":
    main()
