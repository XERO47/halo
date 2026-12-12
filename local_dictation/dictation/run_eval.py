"""Credential-free evaluation of the base model, the SFT checkpoint or the DPO checkpoint.

Reads a frozen evaluation set (downloaded from the public dataset repo when data/ lacks it),
refuses it unless its sha256 matches the freeze, decodes greedily with Transformers exactly as
the training runs did (bf16, left padding, 192 new tokens), scores every answer with
dictation.corpus.score and writes one row per case. Run from the local_dictation folder:

  python -m dictation.run_eval --set test2 --model dpo --seed 1 --out /tmp/dictation-evals/dpo-test2-s1.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .corpus import index, prompt, read_jsonl
from .experiments import evaluate, summarize

DATA_REPO = "hemlo231/halo-dictation-cleanup-data"
MODELS = {
    "base": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "sft": ("hemlo231/halo-dictation-cleanup-qwen2.5-0.5b-sft", "6c5792a3262336964f8c555de74b0ea5944ba22b"),
    "dpo": ("hemlo231/halo-dictation-cleanup-qwen2.5-0.5b", "661d099922109d9715d18dba47425e192d8bac7c"),
}
FROZEN_SHA256 = {
    "data/llm/test2.jsonl": "a11e2f5d55b0a6501eeb1a44a44946beaef132cba8d4afc5bed1b2ef7f235ea7",
    "data/llm/test.jsonl": "7119685703c4fbdeef176bb803a6763af80d21e7671ba7083548b8aa706f466f",
    "data/seed.jsonl": "aa9f9ba4640007a847410957305c82faacc62c612ceccc70214ce8ace523e55b",
}
SETS = {
    "test2": ("data/llm/test2.jsonl",),
    "test": ("data/llm/test.jsonl", "data/seed.jsonl"),
}


def load_frozen(path: str) -> list[dict]:
    """The rows of one frozen file, from data/ or the dataset repo; raises on a hash mismatch."""
    local = Path(path)
    if not local.exists():
        local = Path(hf_hub_download(DATA_REPO, path, repo_type="dataset"))
    digest = hashlib.sha256(local.read_bytes()).hexdigest()
    if digest != FROZEN_SHA256[path]:
        raise ValueError(f"{path} hashes to {digest}, not the frozen {FROZEN_SHA256[path]}")
    return read_jsonl(local)


def load_cases(name: str) -> dict[str, dict]:
    return index([row for path in SETS[name] for row in load_frozen(path)], "test")


def generate(model_id: str, revision: str | None, messages: list[list[dict]], batch_size: int,
             max_new_tokens: int) -> list[str]:
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16).cuda().eval()
    outputs = []
    for start in range(0, len(messages), batch_size):
        texts = [tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                 for m in messages[start:start + batch_size]]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            generated = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False,
                                       temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                       pad_token_id=tokenizer.pad_token_id)
        new_tokens = generated[:, encoded["input_ids"].shape[1]:]
        outputs += [t.strip() for t in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]
        sys.stderr.write(f"[{min(start + batch_size, len(messages))}/{len(messages)}]\n")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=tuple(SETS), required=True)
    parser.add_argument("--model", required=True,
                        help="base, sft, dpo, or a Hub repo id / local checkpoint folder")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--seed", type=int, required=True,
                        help="seeds torch and the order cases are batched in; decoding is greedy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--limit", type=int, default=0, help="first N cases only (smoke runs)")
    args = parser.parse_args()

    model_id, revision = MODELS.get(args.model, (args.model, None))
    revision = args.revision or revision
    cases = load_cases(args.set)
    if args.limit:
        cases = dict(list(cases.items())[:args.limit])
    keys = list(cases)
    set_seed(args.seed)
    order = keys[:]
    random.Random(args.seed).shuffle(order)
    answers = dict(zip(order, generate(model_id, revision, [prompt(cases[k]) for k in order],
                                       args.batch_size, args.max_new_tokens), strict=True))
    results = evaluate(cases, answers)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as sink:
        for key in keys:
            case, result = cases[key], results[key]
            sink.write(json.dumps({"id": key, "kind": case["kind"], "subtype": case.get("subtype"),
                                   "accepted": result["accepted"], "critical": result["critical_error"],
                                   "unchanged": result["unchanged"], "text": answers[key]},
                                  ensure_ascii=False) + "\n")
    summary = summarize(cases, results)
    accepted = sum(v["accepted"] for v in summary["by_kind"].values())
    critical = sum(v["critical"] for v in summary["by_kind"].values())
    sys.stdout.write(json.dumps({"out": str(args.out), "set": args.set, "model": args.model, "model_id": model_id,
                                 "revision": revision, "seed": args.seed, "cases": len(cases), "accepted": accepted,
                                 "critical": critical, "corrections": summary["corrections"],
                                 "accidental_edits": summary["accidental_edits"], "fillers": summary["fillers"]},
                                ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
