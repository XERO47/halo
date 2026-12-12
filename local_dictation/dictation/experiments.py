"""Inputs for the Modal training stages and the reports read from their outputs.

  python -m dictation.experiments report runs/modal/stage1     # dev by category, matched pairs
  python -m dictation.experiments grpo runs/modal/stage1       # GRPO sample audit
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .corpus import index, normalize, pack_grpo, prompt, read_jsonl, score, validate

SEED = "data/seed.jsonl"
LLM = Path("data/llm")
TEMPLATE_DEV = "data/synthetic/dev_synthetic.jsonl"
GRPO_COMPLETION_BATCH = 8
MATCHED_LR = 5.0e-6
STOPWORDS = set(
    "a an the and or but to of in on at for with by from is are was were be been it its this that "
    "i we you he she they me us him her them my our your his their so as if then than do does did "
    "will would can could should shall may might must just also please".split()
)


def all_cases():
    """Seed plus every LLM split, validated together so no family or transcript crosses splits."""
    cases = read_jsonl(SEED) + [row for name in ("sft_train", "grpo_prompts_train", "dev", "test")
                                for row in read_jsonl(LLM / f"{name}.jsonl")]
    validate(cases)
    return cases


def eval_sets():
    seed = read_jsonl(SEED)
    template = read_jsonl(TEMPLATE_DEV)
    validate(template)
    return {
        "dev": index(read_jsonl(LLM / "dev.jsonl"), "dev"),
        "seed_dev": index(seed, "dev"),
        "template_dev": index(template, "dev"),
    }


def items(cases):
    return [{"id": key, "messages": prompt(case)} for key, case in cases.items()]


def sft_rows(cases):
    return [{"prompt": prompt(case) + [{"role": "assistant", "content": case["target"]}]} for case in cases]


def stage1_payload(smoke, epochs, lr):
    all_cases()
    train = index(read_jsonl(SEED) + read_jsonl(LLM / "sft_train.jsonl"), "train")
    grpo = index(read_jsonl(LLM / "grpo_prompts_train.jsonl"), "train")
    sets = {name: items(cases) for name, cases in eval_sets().items()}
    grpo_items = items(grpo)
    if smoke:
        sets = {name: rows[:16] for name, rows in sets.items()}
        grpo_items = grpo_items[:16]
    print(f"SFT rows {len(train)}; eval sets {({k: len(v) for k, v in sets.items()})}; GRPO prompts {len(grpo_items)}")
    return {"smoke": smoke, "sft_name": "sft-smoke" if smoke else "sft", "sft_rows": sft_rows(train.values()),
            "sft_epochs": epochs, "sft_lr": lr, "eval_sets": sets, "grpo_items": grpo_items}


def grpo_groups(stage_dir):
    grpo = index(read_jsonl(LLM / "grpo_prompts_train.jsonl"), "train")
    candidates = {row["id"]: row["candidates"] for row in read_jsonl(Path(stage_dir) / "sft.grpo_candidates.jsonl")}
    grpo = {key: grpo[key] for key in candidates}
    return grpo, candidates, *pack_grpo(grpo, candidates)


def stage2_payload(smoke=False):
    stage_dir = "runs/modal/stage1-smoke" if smoke else "runs/modal/stage1"
    meta = json.loads((Path(stage_dir) / "meta.json").read_text(encoding="utf-8"))
    grpo, candidates, groups, skipped = grpo_groups(stage_dir)
    if smoke:
        grpo = {key: grpo[key] for key in candidates}
    if not groups:
        raise SystemExit(f"No GRPO groups have reward spread ({skipped} skipped)")
    completions = sum(len(g["completions"]) for g in groups)
    print(f"GRPO groups {len(groups)} with {completions} completions (skipped {skipped} without reward spread); "
          f"extra SFT on {len(grpo)} targets, step count matched to GRPO in the container, lr {MATCHED_LR}")
    return {
        "sft_dir": meta["sft"]["model_dir"], "grpo_name": "grpo-smoke" if smoke else "grpo",
        "extra_name": "extra-sft-smoke" if smoke else "extra-sft",
        "groups": groups, "grpo_accum": GRPO_COMPLETION_BATCH, "lr": MATCHED_LR,
        "extra_rows": sft_rows(grpo.values()),
        "eval_sets": {name: items(cases)[:16] if smoke else items(cases) for name, cases in eval_sets().items()},
    }


def final_test_payload():
    stage1 = json.loads(Path("runs/modal/stage1/meta.json").read_text(encoding="utf-8"))
    stage2 = json.loads(Path("runs/modal/stage2/meta.json").read_text(encoding="utf-8"))
    all_cases()
    test = index(read_jsonl(LLM / "test.jsonl") + read_jsonl(SEED), "test")
    return {"items": items(test), "models": {
        "base": stage1["base_model"], "sft": stage1["sft"]["model_dir"],
        "grpo": stage2["grpo"]["model_dir"], "extra_sft": stage2["extra_sft"]["model_dir"],
    }}


def unchanged_loss(case, answer):
    """Content words of the reference that the answer dropped (a fact the speaker never revised)."""
    have = set(normalize(answer))
    forbid = {tok for item in case.get("forbid", []) for tok in normalize(item)}
    return sorted({tok for tok in normalize(case["target"]) if tok not in STOPWORDS
                   and tok not in forbid and tok not in have})


def evaluate(cases, predictions):
    """Per case: score plus whether the answer left the transcript untouched."""
    rows = {}
    for key, case in cases.items():
        answer = predictions[key]
        result = score(case, answer)
        result["unchanged"] = normalize(answer) == normalize(case["raw"])
        result["dropped"] = unchanged_loss(case, answer)
        rows[key] = result
    return rows


def summarize(cases, results):
    """Corrections fixed and accidental edits, kept apart, plus per-subtype acceptance."""
    by_kind = defaultdict(Counter)
    by_subtype = defaultdict(Counter)
    for key, case in cases.items():
        r = results[key]
        for bucket in (by_kind[case["kind"]], by_subtype[f"{case['kind']}/{case['subtype']}"] if "subtype" in case else Counter()):
            bucket.update(total=1, accepted=int(r["accepted"]), critical=int(r["critical_error"]),
                          unchanged=int(r["unchanged"]), dropped=int(bool(r["dropped"]) and not r["accepted"]))
    repair = by_kind["repair"]
    protected = by_kind["preserve"] + by_kind["clean"]
    return {
        "corrections": {"total": repair["total"], "fixed": repair["accepted"],
                        "kept_superseded_or_lost_fact": repair["critical"], "left_unedited": repair["unchanged"]},
        "accidental_edits": {"total": protected["total"], "edited": protected["total"] - protected["accepted"],
                             "critical": protected["critical"]},
        "fillers": {"total": by_kind["filler"]["total"], "cleaned": by_kind["filler"]["accepted"],
                    "critical": by_kind["filler"]["critical"]},
        "by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
        "by_subtype": {k: dict(v) for k, v in sorted(by_subtype.items())},
    }


def matched_pairs(cases, results):
    """Template bundles share one set of facts: does the model fix the correction and keep the alternative?"""
    bundles = defaultdict(dict)
    for key, case in cases.items():
        bundles[case["bundle"]].setdefault(case["kind"] if case["kind"] != "preserve" else case["subtype"].split("-")[0], []).append(key)
    outcome = Counter()
    for members in bundles.values():
        repairs, alternatives = members.get("repair", []), members.get("alternative", [])
        if not repairs or not alternatives:
            continue
        fixed = all(results[k]["accepted"] for k in repairs)
        kept = all(results[k]["accepted"] for k in alternatives)
        outcome.update(bundles=1, both=int(fixed and kept), fixed_only=int(fixed and not kept),
                       kept_only=int(kept and not fixed), neither=int(not fixed and not kept))
    return dict(outcome)


def load_predictions(path):
    return {row["id"]: row["text"] for row in read_jsonl(path)}


def report(stage_dir):
    stage_dir = Path(stage_dir)
    sets = eval_sets()
    out = {}
    for path in sorted(stage_dir.glob("*.jsonl")):
        tag, _, name = path.stem.partition(".")
        if name not in sets:
            continue
        predictions = load_predictions(path)
        cases = {k: v for k, v in sets[name].items() if k in predictions}
        results = evaluate(cases, predictions)
        summary = summarize(cases, results)
        if name == "template_dev":
            summary["matched_pairs"] = matched_pairs(cases, results)
        out[f"{tag}.{name}"] = summary
    (stage_dir / "report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for key, summary in out.items():
        line = {k: summary[k] for k in ("corrections", "accidental_edits", "fillers")}
        print(key, json.dumps(line))
        if "matched_pairs" in summary:
            print("   matched pairs", summary["matched_pairs"])
    return out


def grpo_audit(stage_dir, examples=12):
    grpo, candidates, groups, skipped = grpo_groups(stage_dir)
    stats = Counter()
    top_drops = []
    for key, case in grpo.items():
        distinct = list(dict.fromkeys(c.strip() for c in candidates[key] if c.strip()))
        scored = [(score(case, c), c) for c in distinct]
        rewards = [s["reward"] for s, _ in scored]
        stats.update(prompts=1, distinct=len(distinct))
        right = any(s["accepted"] for s, _ in scored)
        wrong = any(not s["accepted"] for s, _ in scored)
        stats.update(all_right=int(right and not wrong), all_wrong=int(wrong and not right),
                     mixed=int(right and wrong), spread=int(len(set(rewards)) > 1))
        best = max(rewards)
        stats[f"best_reward_{best:+.1f}"] += 1
        for s, text in scored:
            if s["reward"] == best and not s["accepted"]:
                dropped = unchanged_loss(case, text)
                if dropped and len(set(rewards)) > 1:
                    stats["top_reward_drops_unchanged"] += 1
                    top_drops.append({"id": key, "kind": case["kind"], "raw": case["raw"], "target": case["target"],
                                      "answer": text, "reward": s["reward"], "dropped": dropped,
                                      "group_rewards": sorted(rewards, reverse=True)})
                    break
        for s, text in scored:
            if s["reward"] == 0.0 and unchanged_loss(case, text):
                stats["zero_reward_with_dropped_fact"] += 1
    stats.update(groups_kept=len(groups), groups_skipped=skipped)
    print(json.dumps(dict(stats), indent=2))
    for row in top_drops[:examples]:
        print(json.dumps(row, ensure_ascii=False))
    (Path(stage_dir) / "grpo_audit.json").write_text(
        json.dumps({"stats": dict(stats), "top_reward_drops": top_drops}, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats, top_drops


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["report", "grpo"])
    cli.add_argument("stage_dir")
    args = cli.parse_args()
    (report if args.command == "report" else grpo_audit)(args.stage_dir)


if __name__ == "__main__":
    main()
