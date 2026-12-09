"""Credential-free evaluation of the base model or the frozen adapter, in the Halo image.

Regenerates the cases with the frozen generator settings, refuses them unless their
content hash matches the frozen split, decodes greedily with Transformers (+ PEFT
for the adapter) using the reason-first prompt and 128-token cap, scores with
guardrail.score, and writes one prediction row per case:

  python -m guardrail.run_eval --split test --seed 1 --out evals/base-s1.jsonl
  python -m guardrail.run_eval --split test --seed 1 --out evals/v2rf-s1.jsonl \
      --adapter <hf repo id or local adapter dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from guardrail.make_dataset import (
    DEFAULT_TEST_PAIRS_PER_FAMILY,
    DEFAULT_TRAIN_PAIRS_PER_FAMILY,
    DEFAULT_VAL_PAIRS_PER_FAMILY,
    build_corpus,
)
from guardrail.prompts import build_eval_messages
from guardrail.report import count_stats
from guardrail.score import score_prediction

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
# sha256 of the split's cases without gold_comparison/axis, json.dumps(sort_keys=True, ensure_ascii=False)
FROZEN_SPLIT_SHA256 = {
    "val": "7f2362b6ba2fa33a3d189832673654f8d899c9b2181293f38ee910f939799913",
    "test": "0c3285713dc26c7de365ef87421014eaa56de0fd5694b30c97f0d7977f51c775",
}


def load_frozen_cases(split: str) -> list[dict]:
    """The split's cases from the frozen generator settings; raises if they differ from the freeze."""
    args = argparse.Namespace(
        train_pairs_per_family=DEFAULT_TRAIN_PAIRS_PER_FAMILY,
        val_pairs_per_family=DEFAULT_VAL_PAIRS_PER_FAMILY,
        test_pairs_per_family=DEFAULT_TEST_PAIRS_PER_FAMILY,
        heldout_test_pairs_per_family=DEFAULT_TEST_PAIRS_PER_FAMILY,
        train_axes="all",
        target="reason_first",
    )
    cases = [c for c in build_corpus(args) if c["split"] == split]
    hashed = [{k: v for k, v in c.items() if k not in ("gold_comparison", "axis")} for c in cases]
    digest = hashlib.sha256(json.dumps(hashed, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if digest != FROZEN_SPLIT_SHA256[split]:
        raise ValueError(f"regenerated {split} cases hash to {digest}, not the frozen "
                         f"{FROZEN_SPLIT_SHA256[split]}; check out the frozen guardrail code")
    return cases


def _load_model(adapter: str, adapter_revision: str | None):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, revision=adapter_revision)
    model.eval()
    return tokenizer, model


def _generate(tokenizer, model, cases: list[dict], prompt: str, max_tokens: int,
              batch_size: int) -> list[str]:
    texts = [tokenizer.apply_chat_template(build_eval_messages(c, prompt), tokenize=False,
                                           add_generation_prompt=True) for c in cases]
    outputs: list[str] = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start + batch_size], return_tensors="pt", padding=True,
                          add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            generated = model.generate(
                **batch, max_new_tokens=max_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = generated[:, batch["input_ids"].shape[1]:]
        outputs += tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        sys.stderr.write(f"[{min(start + batch_size, len(texts))}/{len(texts)}]\n")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=tuple(FROZEN_SPLIT_SHA256), default="test")
    parser.add_argument("--adapter", default="", help="HF repo id or local adapter dir; empty scores the base model")
    parser.add_argument("--adapter-revision", default=None)
    parser.add_argument("--seed", type=int, required=True,
                        help="seeds torch and the order cases are batched in; decoding is greedy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="first N cases only (smoke runs)")
    parser.add_argument("--prompt", default="reason_first")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    cases = load_frozen_cases(args.split)
    if args.limit:
        cases = cases[:args.limit]
    set_seed(args.seed)
    order = list(range(len(cases)))
    random.Random(args.seed).shuffle(order)

    tokenizer, model = _load_model(args.adapter, args.adapter_revision)
    shuffled = _generate(tokenizer, model, [cases[i] for i in order], args.prompt,
                         args.max_tokens, args.batch_size)
    raw_by_index = dict(zip(order, shuffled, strict=True))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    preds = {}
    with args.out.open("w", encoding="utf-8") as fh:
        for i, case in enumerate(cases):
            raw = raw_by_index[i]
            row = {
                "case_id": case["case_id"], "pair_id": case["pair_id"], "family": case["family"],
                "family_group": case["family_group"], "template_slot": case["template_slot"],
                "language": case["language"], **score_prediction(case["gold_verdict"], raw), "raw": raw,
            }
            preds[case["case_id"]] = row
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = count_stats({c["case_id"]: c for c in cases}, preds, lambda _case: True)
    summary = {"out": str(args.out), "split": args.split, "adapter": args.adapter or None,
               "seed": args.seed, **stats}
    sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
