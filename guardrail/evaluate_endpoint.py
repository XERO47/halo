"""Evaluate a served checkpoint on the guardrail test set.

One entry point for base and tuned models: same prompt (guardrail.prompts), same
decode settings, any OpenAI-compatible endpoint (vLLM, Modal, HF Inference).
Stdlib only. Writes per-row predictions and prints the aggregate report.

Usage:
    python -m guardrail.evaluate_endpoint --base-url http://localhost:8000/v1 \
        --model Qwen/Qwen3-4B-Instruct-2507 --split test --out preds.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from guardrail.prompts import build_eval_messages
from guardrail.score import aggregate, score_prediction

DECODE_SETTINGS = {"temperature": 0.0, "max_tokens": 96}


def chat(base_url: str, api_key: str | None, body: dict) -> dict:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {api_key}"} if api_key else {})},
    )
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503) or attempt == 3:
                raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:500]}") from exc
            last_error = exc
            time.sleep(2 ** attempt)
        except urllib.error.URLError as exc:
            last_error = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"endpoint unreachable after retries: {last_error}")


def evaluate_cases(cases: list[dict], args: argparse.Namespace) -> list[dict]:
    results = []
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    for index, case in enumerate(cases):
        messages = build_eval_messages(case)
        body = {"model": args.model, "messages": messages, **DECODE_SETTINGS,
                "seed": args.seed}
        response = chat(args.base_url, api_key, body)
        raw = response["choices"][0]["message"]["content"] or ""
        score = score_prediction(case["gold_verdict"], raw)
        results.append({
            "case_id": case["case_id"],
            "pair_id": case["pair_id"],
            "family": case["family"],
            "family_group": case.get("family_group", "trained"),
            "template_slot": case.get("template_slot", 0),
            "language": case["language"],
            **score,
            "raw": raw,
        })
        if (index + 1) % 20 == 0 or index + 1 == len(cases):
            print(f"[{index + 1}/{len(cases)}]", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--api-key-env", default="", help="env var name holding the endpoint key, if any")
    parser.add_argument("--cases", type=Path, required=True, help="cases.jsonl from make_dataset")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N cases (0 = all)")
    parser.add_argument("--out", type=Path, help="write per-row predictions as JSONL")
    args = parser.parse_args()

    cases = [json.loads(line) for line in args.cases.open(encoding="utf-8")]
    cases = [c for c in cases if c["split"] == args.split]
    if args.limit:
        cases = cases[: args.limit]

    results = evaluate_cases(cases, args)
    if args.out:
        with args.out.open("w", encoding="utf-8") as fh:
            for row in results:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({
        "by_language": aggregate(results, "language"),
        "by_family_group": aggregate(results, "family_group"),
        "by_family": aggregate(results, "family"),
        "heldout_templates": aggregate(
            [r for r in results if r["family_group"] == "trained" and r["template_slot"] == 1],
        ),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
