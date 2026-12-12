"""A fresh frozen test set (test2) and DPO prompts, built around corrections the model leaves untouched.

test2 uses scenario families and correction phrases that appear nowhere else: not in training, dev, the
first test set or the DPO prompts. Its single corrections either use a test2-only phrase or no stock
correction word at all ("I said five earlier. Two is the time I meant."). Kimi-K3.1-Pro writes it, and
DeepSeek-V4-Pro and GLM-5.4 must both approve every case.

The DPO prompts are training data, written by DeepSeek-V4-Pro and checked by GLM-5.4. Each also carries the
most tempting wrong cleanup, used as the rejected answer when the SFT model never makes a mistake itself.

  python -m dictation.dpo_gen        # writes data/llm/test2.jsonl and data/llm/dpo_prompts_train.jsonl
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import re

from .corpus import normalize, read_jsonl, validate, write_jsonl
from . import llm_gen
from .llm_gen import (NAME_POOL, STYLES, SYSTEM, TEST_MARKERS, HELDOUT_TERMS, TYPES, api_key, build_cases,
                      fetch_batch, report_cost, verify_cases)
from .hard_gen import HELDOUT_PLURAL, VALUES

TEST2_MARKERS = ["I take that back", "let me correct myself", "ignore that last bit", "that came out wrong",
                 "I got that wrong", "change of plan", "erase that", "let me fix that", "wrong word", "delete that",
                 "not quite", "let me try that again"]
DPO_MARKERS = ["I should have said", "to be precise", "what I meant was", "let me restate", "I need to change that",
               "rewind", "update that", "let me put that differently", "I meant to say", "or no"]
# Words that make a correction explicit; an implicit correction may use none of them.
STOCK = re.compile(r"\b(?:no|nope|actually|sorry|wait|i mean|make that|make it|scratch that|correction|oops|"
                   r"instead|rather)\b", re.I)


def phrase_re(phrases):
    return re.compile(r"\b(?:" + "|".join(re.escape(p) for p in phrases) + r")\b", re.I)


TEST2_RE, DPO_RE = phrase_re(TEST2_MARKERS), phrase_re(DPO_MARKERS)
MARKED = {"one", "late-reversal", "shared-value", "two-fact", "quote-plus-correction"}

TEST2_QUOTAS = {"one": 60, "implicit": 40, "shared-value": 20, "quote-plus-correction": 20, "two-fact": 20,
                "late-reversal": 20, "quote-lookalike": 15, "shared-alternative": 15, "similar-clean": 15,
                "quotation": 10, "alternative": 10, "negation": 10, "history": 8, "uncertainty": 7,
                "filler": 15, "clean": 15}                                                   # 300
DPO_QUOTAS = {"one": 80, "implicit": 60, "shared-value": 40, "quote-plus-correction": 40, "two-fact": 20,
              "late-reversal": 20, "quote-lookalike": 40, "shared-alternative": 30, "similar-clean": 30,
              "quotation": 20, "alternative": 20}                                             # 400
TEST2_DOMAINS = """bowling league; blood drive; violin recital; crossword club; ferry tickets; tutoring sessions;
dog walking rota; book fair stall; roof repair; storage unit; parade float; bird watching walk""".replace("\n", " ")
DPO_DOMAINS = """paddleboard rentals; trivia night; cider pressing; office plant care; bike lane survey;
holiday card mailing; jigsaw puzzle swap; laptop repair shop; pumpkin patch visit; neighborhood cleanup;
canoe lessons; bread baking class; skate park; ham radio club; kite festival; lost and found desk;
mini golf outing; poetry reading; flea market booth; pottery kiln schedule""".replace("\n", " ")
LENGTHS = ["one sentence", "one long sentence", "two sentences"]
WRONG_NOTE = ("Also give each item a field \"wrong\": the most tempting incorrect cleanup a careless model would "
              "write, otherwise identical to intended. For a correction: leave the correction in the text, keep "
              "both values, or change the wrong item. For anything else: wrongly apply the look-alike correction, "
              "or drop an option, the quotation or the earlier plan.")


def plan(split, quotas, domains, rng, round_no, batch_size=8):
    domain_list = [d.strip() for d in domains.split(";") if d.strip()]
    types = [sub for sub, count in quotas.items() for _ in range(count)]
    rng.shuffle(types)
    markers = TEST2_MARKERS if split == "test2" else DPO_MARKERS
    batches = []
    for start in range(0, len(types), batch_size):
        items = []
        for sub in types[start:start + batch_size]:
            kind = rng.choice(list(VALUES))
            item = {"n": len(items) + 1, "type": sub, "scenario": rng.choice(domain_list),
                    "style": rng.choice(STYLES), "length": rng.choice(LENGTHS), "names": rng.sample(NAME_POOL, 2),
                    "values": ", ".join(repr(v) for v in rng.sample(VALUES[kind], 2))}
            # test2 corrections always use a test2 phrase; DPO corrections use a new phrase 60% of the time.
            if sub in MARKED and (split == "test2" or rng.random() < 0.6):
                item["marker"] = rng.choice(markers)
            items.append(item)
        batches.append({"id": f"{split}-r{round_no}-{start // batch_size:05d}", "items": items})
    return batches


def message(batch, split):
    lines = ["Write these items. Each item's type description says what may change. Use the suggested values, "
             "never the example values in the type descriptions; vary sentence structure from item to item."]
    for item in batch["items"]:
        marker = f' Signal the correction with exactly this phrase: "{item["marker"]}".' if item.get("marker") else ""
        lines.append(f'{item["n"]}. type={item["type"]}; scenario: {item["scenario"]}. {TYPES[item["type"]]}{marker} '
                     f'Speaker: {item["style"]}; length: {item["length"]}; if people are named, prefer '
                     f'{item["names"][0]} or {item["names"][1]}; values: {item["values"]}.')
    banned = TEST_MARKERS + (DPO_MARKERS if split == "test2" else TEST2_MARKERS)
    lines.append("Never use these phrases: " + ", ".join(banned) + ".")
    lines.append("Never use these words: " + ", ".join(HELDOUT_TERMS) + ".")
    if split == "dpo":
        lines.append(WRONG_NOTE)
    return "\n".join(lines)


def request(args, key, split, quotas, domains, model, round_no):
    cache = args.cache / f"{split}.responses.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["id"]] = row
    batches = plan(split, quotas, domains, random.Random(f"{args.seed}-{split}-{round_no}"), round_no)
    todo = [b for b in batches if b["id"] not in done]
    print(f"{split} round {round_no}: {len(batches)} batches, {len(todo)} to request from {model}", flush=True)
    with ThreadPoolExecutor(args.workers) as pool, cache.open("a", encoding="utf-8") as sink:
        futures = {pool.submit(fetch_batch, args, key, model, [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": message(b, split)}]): b for b in todo}
        for future in as_completed(futures):
            batch = futures[future]
            try:
                content, _ = future.result()
            except Exception as error:
                print(f"  {batch['id']} failed: {str(error)[:200]}", flush=True)
                continue
            row = {"id": batch["id"], "model": model, "items": batch["items"], "content": content}
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            done[batch["id"]] = row
    return [done[b["id"]] for b in batches if b["id"] in done]


def phrasing_problem(case, split):
    """Why a case breaks the phrasing rules of its split, or None."""
    text = case["raw"] + " " + case["target"]
    if HELDOUT_PLURAL.search(text):
        return "held-out term (plural)"
    if split == "test2" and DPO_RE.search(text):
        return "DPO phrase in test2"
    if split == "dpo" and TEST2_RE.search(text):
        return "test2 phrase in training"
    if case["subtype"] == "implicit" and STOCK.search(case["raw"]):
        return "implicit correction with a stock correction word"
    marker = case.get("marker")
    if marker and not re.search(r"\b" + re.escape(marker) + r"\b", case["raw"], re.I):
        return "assigned correction phrase missing"
    if split == "dpo" and not case.get("wrong"):
        return "no wrong answer"
    return None


def build(args, key, split, quotas, domains, model, verifiers, seen):
    cases, rejected = [], Counter()
    for round_no in range(args.rounds):
        have = Counter(case["subtype"] for case in cases)
        missing = {sub: quota - have[sub] for sub, quota in quotas.items() if quota > have[sub]}
        if not missing:
            break
        rows = request(args, key, split, {sub: math.ceil(gap * args.overgen) for sub, gap in missing.items()},
                       domains, model, round_no)
        fresh, why = build_cases(split, rows, seen, random.Random(f"{args.seed}-{split}-style-{round_no}"))
        rejected.update(why)
        kept = []
        for case in fresh:
            reason = phrasing_problem(case, split)
            if reason:
                rejected[reason] += 1
            else:
                kept.append(case)
        for verifier in verifiers:
            kept, unverified = verify_cases(args, key, verifier, split, kept)
            rejected.update({f"{k} ({verifier.split('/')[-1]})": v for k, v in unverified.items()})
        cases += kept
    out, have = [], Counter()
    for case in cases:
        if have[case["subtype"]] < quotas[case["subtype"]]:
            have[case["subtype"]] += 1
            out.append(case)
    for number, case in enumerate(out, 1):
        case["id"] = f"llm-{split}-{number:05d}"
    print(f"{split}: kept {len(out)}; by type {dict(have)}; rejected {dict(rejected)}", flush=True)
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    cli.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    cli.add_argument("--base-url", default=llm_gen.BASE_URL)
    cli.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Pro-0813")
    cli.add_argument("--test-model", default="moonshotai/Kimi-K3.1-Pro")
    cli.add_argument("--verifier", default="zai-org/GLM-5.4")
    cli.add_argument("--test-verifiers", default="deepseek-ai/DeepSeek-V4-Pro-0813,zai-org/GLM-5.4")
    cli.add_argument("--only", choices=["test2", "dpo"], help="Build one split only")
    cli.add_argument("--overgen", type=float, default=1.4)
    cli.add_argument("--rounds", type=int, default=4)
    cli.add_argument("--workers", type=int, default=32)
    cli.add_argument("--verify-workers", type=int, default=24)
    cli.add_argument("--temperature", type=float, default=0.9)
    cli.add_argument("--max-tokens", type=int, default=16000)
    cli.add_argument("--no-json-mode", action="store_true")
    cli.add_argument("--extra-body")
    cli.add_argument("--verify-extra-body")
    cli.add_argument("--seed", type=int, default=20261214)
    cli.add_argument("--cache", type=Path, default=Path("runs/llm-cache-dpo"))
    cli.add_argument("--out", type=Path, default=Path("data/llm"))
    args = cli.parse_args()
    key = api_key(args.api_key_env)
    if not key:
        raise SystemExit(f"Set {args.api_key_env} first (the key is never stored or printed).")
    llm_gen.EXTRA_MARKERS[:] = TEST2_MARKERS + DPO_MARKERS

    names = ("sft_train", "grpo_prompts_train", "dev", "test", "rl_prompts_train", "dev_hard")
    existing = read_jsonl("data/seed.jsonl") + [row for name in names for row in read_jsonl(args.out / f"{name}.jsonl")]
    seen = {tuple(normalize(case["raw"])) for case in existing}
    built = {}
    if args.only in (None, "test2"):
        built["test2"] = build(args, key, "test2", TEST2_QUOTAS, TEST2_DOMAINS, args.test_model,
                               args.test_verifiers.split(","), seen)
    if args.only in (None, "dpo"):
        built["dpo"] = build(args, key, "dpo", DPO_QUOTAS, DPO_DOMAINS, args.model, [args.verifier], seen)
    others = [read_jsonl(args.out / f) for f in ("test2.jsonl", "dpo_prompts_train.jsonl") if (args.out / f).exists()]
    validate(existing + [c for cases in built.values() for c in cases] +
             ([] if args.only is None else [c for rows in others for c in rows
                                            if not c["id"].startswith(f"llm-{args.only}-")]))
    for split, cases in built.items():
        write_jsonl(args.out / ("test2.jsonl" if split == "test2" else "dpo_prompts_train.jsonl"), cases)
    print("Wrote " + ", ".join(f"{split} {len(cases)}" for split, cases in built.items()) + "; validated with every split.")
    report_cost(args, key)


if __name__ == "__main__":
    main()
