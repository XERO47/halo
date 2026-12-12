"""Hard RL prompts and a hard dev set, written as matched pairs around the SFT model's remaining failures.

Each pair shares one scenario, its people and its values: a correction and a control that must not change.

  shared-value          "eight chairs and eight tables, no, nine tables"   keep eight chairs
  shared-alternative    "eight chairs and eight or nine tables"            keep everything
  quote-plus-correction a quote stays, the speaker's own correction applies
  quote-lookalike       "...to the 5th, but Rosa said, quote, not the 5th, the 6th, unquote"   keep both
  two-fact              two different facts revised
  similar-clean         the same kinds of facts, nothing to change

  python -m dictation.hard_gen            # writes data/llm/rl_prompts_train.jsonl and data/llm/dev_hard.jsonl

Scenario families are new: none appears in training, dev or test. The final test set is untouched.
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

PAIRS = {
    "shared": ("shared-value", "shared-alternative"),
    "quote": ("quote-plus-correction", "quote-lookalike"),
    "two": ("two-fact", "similar-clean"),
}
RL_PAIRS = {"shared": 55, "quote": 50, "two": 45}      # 300 prompts
HDEV_PAIRS = {"shared": 25, "quote": 25, "two": 25}    # 150 cases
RL_DOMAINS = """kayak club outings; pottery class orders; office relocation; science fair judging; food truck rota;
choir robe fittings; marathon water tables; escape room bookings; dog grooming appointments; aquarium field trip;
furniture assembly; garage sale; bike courier routes; ice rink rentals; cooking class supplies; seed library swaps;
snow removal crew; quilting circle; robotics club parts; window washing crew; golf lessons; theme park day trip;
scuba course; summer camp sign-ups; farm stand deliveries""".replace("\n", " ")
HDEV_DOMAINS = """hiking club permits; candle making class; apartment viewing tours; orchestra seating chart;
vineyard tour; archery range; makerspace laser cutter; sailing regatta; mural painting project;
comic book convention; rock climbing gym; tree planting day""".replace("\n", " ")
LENGTHS = ["one long sentence", "two sentences", "two or three sentences"]
# Suggested values per pair, so the writer does not reuse the examples in the type descriptions.
VALUES = {
    "count": "two three six seven nine ten eleven twelve fifteen eighteen twenty twenty-four thirty forty fifty".split(),
    "day": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
    "date": "the 2nd|the 6th|the 9th|the 11th|the 14th|the 17th|the 20th|the 23rd|the 27th|the 30th".split("|"),
    "time": "seven fifteen|eight thirty|nine|ten forty-five|noon|one thirty|two|three fifteen|four|six thirty".split("|"),
    "money": "twelve dollars|twenty dollars|thirty-five dollars|sixty dollars|eighty dollars|a hundred and ten dollars".split("|"),
    "place": "Room C|the north gate|Hall 2|the side entrance|the upper deck|Lot B|the back patio|Bay 7".split("|"),
}


def value_hint(name, rng):
    """A concrete suggestion of values for one pair."""
    if name == "shared":
        kind = rng.choice(["count", "count", "money", "time", "day", "date"])
        old, new = rng.sample(VALUES[kind], 2)
        return f"shared value {old!r}; the corrected item becomes {new!r}; pick everyday items that fit the scenario"
    if name == "quote":
        kind = rng.choice(list(VALUES))
        a, b = rng.sample(VALUES[kind], 2)
        c, d = rng.sample(VALUES[rng.choice([k for k in VALUES if k != kind])], 2)
        return f"quoted values {a!r} and {b!r}; the speaker's own value {c!r}, corrected to {d!r} where the type has a correction"
    first, second = rng.sample(list(VALUES), 2)
    a, b = rng.sample(VALUES[first], 2)
    c, d = rng.sample(VALUES[second], 2)
    return f"first fact {a!r} replaced by {b!r}; second fact {c!r} replaced by {d!r}"
PAIR_NOTE = ("Items that share a pair label are a matched pair: use the same scenario, the same people and the "
             "same values in both, so they differ only in what the type says.")


def plan(split, pairs, domains, rng, round_no, batch_pairs=4):
    domain_list = [d.strip() for d in domains.split(";") if d.strip()]
    units = [name for name, count in pairs.items() for _ in range(count)]
    rng.shuffle(units)
    batches = []
    for start in range(0, len(units), batch_pairs):
        items = []
        for offset, name in enumerate(units[start:start + batch_pairs]):
            label = f"{split}-r{round_no}-p{start + offset:04d}"
            shared = {"scenario": rng.choice(domain_list), "style": rng.choice(STYLES),
                      "length": rng.choice(LENGTHS), "names": rng.sample(NAME_POOL, 2), "pair": label,
                      "values": value_hint(name, rng)}
            for subtype in PAIRS[name]:
                items.append({"n": len(items) + 1, "type": subtype, **shared})
        batches.append({"id": f"{split}-r{round_no}-{start // batch_pairs:05d}", "items": items})
    return batches


def message(batch):
    lines = ["Write these items. Each item's type description says what may change. " + PAIR_NOTE +
             " Use the suggested values and items, never the example values or items in the type descriptions;"
             " vary sentence structure from item to item."]
    for item in batch["items"]:
        lines.append(f'{item["n"]}. pair={item["pair"]}; type={item["type"]}; scenario: {item["scenario"]}. '
                     f'{TYPES[item["type"]]} Speaker: {item["style"]}; length: {item["length"]}; '
                     f'if people are named, prefer {item["names"][0]} or {item["names"][1]}; '
                     f'values: {item["values"]}.')
    lines.append("Never use these phrases: " + ", ".join(TEST_MARKERS) + ".")
    lines.append("Never use these words: " + ", ".join(HELDOUT_TERMS) + ".")
    return "\n".join(lines)


def request(args, key, split, pairs, domains, round_no):
    cache = args.cache / f"{split}.responses.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["id"]] = row
    batches = plan(split, pairs, domains, random.Random(f"{args.seed}-{split}-{round_no}"), round_no)
    todo = [b for b in batches if b["id"] not in done]
    print(f"{split} round {round_no}: {len(batches)} batches, {len(todo)} to request", flush=True)
    with ThreadPoolExecutor(args.workers) as pool, cache.open("a", encoding="utf-8") as sink:
        futures = {pool.submit(fetch_batch, args, key, args.model, [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": message(b)}]): b for b in todo}
        for future in as_completed(futures):
            batch = futures[future]
            try:
                content, _ = future.result()
            except Exception as error:
                print(f"  {batch['id']} failed: {str(error)[:200]}", flush=True)
                continue
            row = {"id": batch["id"], "model": args.model, "items": batch["items"], "content": content}
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            done[batch["id"]] = row
    return [done[b["id"]] for b in batches if b["id"] in done]


HELDOUT_PLURAL = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in HELDOUT_TERMS) + r")(?:s|es)?\b", re.I)


def pair_kind(case):
    return next(name for name, types in PAIRS.items() if case["subtype"] in types)


def complete_pairs(cases, quotas):
    """Keep whole pairs first, up to each pair type's quota, then top up with single cases."""
    by_bundle = {}
    for case in cases:
        by_bundle.setdefault(case["bundle"], []).append(case)
    kept, have = [], Counter()
    for members in by_bundle.values():
        name = pair_kind(members[0])
        if len(members) == 2 and have[name] < quotas[name]:
            have[name] += 1
            kept += members
    return kept, have


def build(args, key, split, pairs, domains, verifiers, seen):
    cases, rejected = [], Counter()
    for round_no in range(args.rounds):
        _, have = complete_pairs(cases, pairs)
        missing = {name: pairs[name] - have[name] for name in pairs if have[name] < pairs[name]}
        if not missing:
            break
        ask = {name: math.ceil(gap * args.overgen) for name, gap in missing.items()}
        rows = request(args, key, split, ask, domains, round_no)
        fresh, why = build_cases(split, rows, seen, random.Random(f"{args.seed}-{split}-style-{round_no}"))
        rejected.update(why)
        plural = [c for c in fresh if HELDOUT_PLURAL.search(c["raw"] + " " + c["target"])]
        rejected["held-out term (plural)"] += len(plural)
        fresh = [c for c in fresh if c not in plural]
        for verifier in verifiers:
            fresh, unverified = verify_cases(args, key, verifier, split, fresh)
            rejected.update({f"{k} ({verifier.split('/')[-1]})": v for k, v in unverified.items()})
        cases += fresh
    kept, have = complete_pairs(cases, pairs)
    for number, case in enumerate(kept, 1):
        case["id"] = f"llm-{split}-{number:05d}"
    print(f"{split}: {len(kept)} cases in {dict(have)} pairs; rejected {dict(rejected)}", flush=True)
    return kept


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    cli.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    cli.add_argument("--base-url", default=llm_gen.BASE_URL)
    cli.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Pro-0813")
    cli.add_argument("--verifier", default="zai-org/GLM-5.4")
    cli.add_argument("--dev-verifiers", default="zai-org/GLM-5.4,moonshotai/Kimi-K3.1-Pro")
    cli.add_argument("--overgen", type=float, default=1.4)
    cli.add_argument("--rounds", type=int, default=4)
    cli.add_argument("--workers", type=int, default=32)
    cli.add_argument("--verify-workers", type=int, default=24)
    cli.add_argument("--temperature", type=float, default=0.9)
    cli.add_argument("--max-tokens", type=int, default=16000)
    cli.add_argument("--no-json-mode", action="store_true")
    cli.add_argument("--extra-body")
    cli.add_argument("--verify-extra-body")
    cli.add_argument("--seed", type=int, default=20261213)
    cli.add_argument("--cache", type=Path, default=Path("runs/llm-cache-hard-v2"))
    cli.add_argument("--out", type=Path, default=Path("data/llm"))
    args = cli.parse_args()
    key = api_key(args.api_key_env)
    if not key:
        raise SystemExit(f"Set {args.api_key_env} first (the key is never stored or printed).")

    existing = read_jsonl("data/seed.jsonl") + [row for name in ("sft_train", "grpo_prompts_train", "dev", "test")
                                                 for row in read_jsonl(args.out / f"{name}.jsonl")]
    seen = {tuple(normalize(case["raw"])) for case in existing}
    rl = build(args, key, "rl", RL_PAIRS, RL_DOMAINS, [args.verifier], seen)
    hdev = build(args, key, "hdev", HDEV_PAIRS, HDEV_DOMAINS, args.dev_verifiers.split(","), seen)
    validate(existing + rl + hdev)
    write_jsonl(args.out / "rl_prompts_train.jsonl", rl)
    write_jsonl(args.out / "dev_hard.jsonl", hdev)
    print(f"Wrote {len(rl)} RL prompts and {len(hdev)} hard dev cases; validated with every other split.")
    report_cost(args, key)


if __name__ == "__main__":
    main()
