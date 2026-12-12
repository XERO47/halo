"""Build training inputs and evaluate a dictation cleanup model."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .corpus import check_predictions, index, pack_grpo, prompt, read_jsonl as read_one, score, validate, write_jsonl


DEFAULT_CASES = ["data/seed.jsonl"]


def read_jsonl(paths):
    """Read one JSONL path, or concatenate several (for example seed plus synthetic cases)."""
    if isinstance(paths, (str, Path)):
        return read_one(paths)
    return [row for path in paths for row in read_one(path)]


def prepare(args):
    cases = read_jsonl(args.cases)
    indexed = index(cases, "train")
    directory = Path(args.out)
    write_jsonl(directory / "sft.jsonl", (
        {"prompt": prompt(case) + [{"role": "assistant", "content": case["target"]}]}
        for case in indexed.values()
    ))
    write_jsonl(directory / "rollout_prompts.jsonl", (
        {"id": case["id"], "prompt": prompt(case)} for case in indexed.values()
    ))
    print(f"{len(indexed)} training cases exported in Halo SFT format")


def evaluate(args):
    selected = index(read_jsonl(args.cases), args.split)
    predictions = (
        check_predictions(selected, read_jsonl(args.predictions), "text")
        if args.predictions
        else {key: case["raw"] for key, case in selected.items()}
    )
    slices = defaultdict(Counter)
    details = []
    for key, case in selected.items():
        answer = predictions[key]
        evaluation = score(case, answer)
        for name in ("overall", case["kind"]):
            slices[name].update({
                "total": 1,
                "accepted": int(evaluation["accepted"]),
                "critical_error": int(evaluation["critical_error"]),
            })
        details.append({"id": key, "text": answer, **evaluation})
    print(json.dumps(slices, indent=2))
    if args.out:
        write_jsonl(args.out, details)


def prepare_grpo(args):
    selected = index(read_jsonl(args.cases), "train")
    predictions = check_predictions(selected, read_jsonl(args.candidates), "candidates")
    groups, skipped = pack_grpo(selected, predictions)
    if not groups:
        raise SystemExit(f"No groups have varied rewards. Skipped {skipped} groups.")
    write_jsonl(args.out, groups)
    print(f"Exported {len(groups)} Halo offline-GRPO groups. Skipped {skipped} without reward spread.")


def validate_main(args):
    cases = read_jsonl(args.cases)
    validate(cases)
    print(json.dumps(dict(Counter(case["split"] for case in cases)), sort_keys=True))


def predict_main(args):
    from .inference import predict
    predict(args)


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name, callback in (
        ("validate", validate_main), ("prepare", prepare),
        ("score", evaluate), ("pack-grpo", prepare_grpo), ("predict", predict_main),
    ):
        command = commands.add_parser(name)
        command.set_defaults(run=callback)
        command.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
        if name == "prepare":
            command.add_argument("--out", required=True)
        if name == "pack-grpo":
            command.add_argument("--candidates", required=True)
            command.add_argument("--out", required=True)
        if name in {"score", "predict"}:
            command.add_argument("--split", choices=["train", "dev", "test"], required=True)
        if name == "score":
            command.add_argument("--predictions")
            command.add_argument("--out")
        if name == "predict":
            command.add_argument("--model", required=True)
            command.add_argument("--out", required=True)
            command.add_argument("--adapter")
            command.add_argument("--device", default="cpu")
            command.add_argument("--samples", type=int, default=1)
            command.add_argument("--temperature", type=float, default=0.8)
            command.add_argument("--max-new-tokens", type=int, default=128)
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--offline", action="store_true")
    return cli.parse_args()


if __name__ == "__main__":
    options = parse()
    options.run(options)
