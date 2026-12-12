"""Two-round offline GRPO on the hard RL prompts, with a matched extra-SFT comparison.

  python -m dictation.rl job sample0        # sample the SFT model on the RL prompts
  python -m modal run modal_app.py::steps --job runs/rl/sample0/job.json
  python -m dictation.rl score 0            # judge, grade, selectively resample, build round-1 groups
  python -m dictation.rl job round1         # GRPO round 1, then sample and predict with its checkpoint
  python -m modal run modal_app.py::steps --job runs/rl/round1/job.json
  python -m dictation.rl score 1            # round-2 groups from the round-1 model's answers
  python -m dictation.rl job round2         # GRPO round 2, matched extra SFT, predictions for every model
  python -m modal run modal_app.py::steps --job runs/rl/round2/job.json
  python -m dictation.rl report             # SFT vs extra SFT vs GRPO on the unseen dev sets
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

from .corpus import index, prompt, read_jsonl, score, validate
from .experiments import LLM, SEED, TEMPLATE_DEV, items, sft_rows, summarize, evaluate, matched_pairs
from .llm_gen import api_key, call_with_retries, BASE_URL
from .reward import grade_all, judge, needs_judging

RL = Path("runs/rl")
SFT_DIR = "/mnt/halo/checkpoints/sft/checkpoint-754"
JUDGE_MODEL = "zai-org/GLM-5.4"
LR = 5.0e-6
SAMPLES = [("t08", 0.8, 1), ("t10", 1.0, 2)]   # first group, then the selective resample
CORRECT, MISTAKE = 0.8, -0.5
FINAL_MODELS = ("base", "sft", "extra-sft", "grpo-r2")  # GRPO round 2 is the frozen candidate


ANCHORS = 300


def rl_cases():
    return index(read_jsonl(LLM / "rl_prompts_train.jsonl"), "train")


def anchor_cases():
    """A fixed, subtype-stratified 300 of the original GRPO prompts. Round 2 samples them too, so the reward
    sees mistakes round 1 introduced outside the hard prompts (late corrections, repeated starts)."""
    import random
    pool = index(read_jsonl(LLM / "grpo_prompts_train.jsonl"), "train")
    by_type = defaultdict(list)
    for key in sorted(pool):
        by_type[pool[key]["subtype"]].append(key)
    rng, picked = random.Random(20261212), []
    for keys in by_type.values():
        picked += rng.sample(keys, round(len(keys) * ANCHORS / len(pool)))
    return {key: pool[key] for key in sorted(picked)}


def round_cases(round_no):
    return rl_cases() if round_no == 0 else {**rl_cases(), **anchor_cases()}


def eval_sets():
    seed, template = read_jsonl(SEED), read_jsonl(TEMPLATE_DEV)
    validate(template)
    return {
        "dev": index(read_jsonl(LLM / "dev.jsonl"), "dev"),
        "hard_dev": index(read_jsonl(LLM / "dev_hard.jsonl"), "dev"),
        "template_dev": index(template, "dev"),
        "seed_dev": index(seed, "dev"),
    }


def sample_steps(model, prefix, cases=None):
    prompts = items(cases if cases is not None else rl_cases())
    return [{"op": "sample", "model": model, "items": prompts, "samples": 8, "temperature": t, "seed": seed,
             "out": f"{prefix}.{name}"} for name, t, seed in SAMPLES]


def predict_step(model):
    return {"op": "predict", "model": model, "tag": model,
            "sets": {name: items(cases) for name, cases in eval_sets().items()}}


def meta(tag):
    return json.loads((Path("runs/modal") / tag / "meta.json").read_text(encoding="utf-8"))


def make_job(name):
    validate(read_jsonl(SEED) + [row for f in ("sft_train", "grpo_prompts_train", "dev", "test", "rl_prompts_train",
                                               "dev_hard") for row in read_jsonl(LLM / f"{f}.jsonl")])
    if name == "sample0":
        job = {"models": {"sft": SFT_DIR},
               "steps": sample_steps("sft", "sft") + [predict_step("sft"), predict_step("base")]}
    elif name == "round1":
        groups = read_jsonl(RL / "groups_r1.jsonl")
        job = {"models": {"sft": SFT_DIR}, "steps": [
            {"op": "grpo", "name": "grpo-r1", "init": "sft", "groups": groups, "lr": LR},
            *sample_steps("grpo-r1", "grpo-r1"), predict_step("grpo-r1")]}
    elif name == "anchor1":
        job = {"models": {"grpo-r1": meta("rl-round1")["models"]["grpo-r1"]},
               "steps": sample_steps("grpo-r1", "grpo-r1", anchor_cases())}
    elif name == "round2":
        round1 = meta("rl-round1")
        r1_steps = next(s["optimizer_steps"] for s in round1["steps"] if s["op"] == "grpo")
        job = {"models": {"sft": SFT_DIR, "grpo-r1": round1["models"]["grpo-r1"]}, "steps": [
            {"op": "grpo", "name": "grpo-r2", "init": "grpo-r1", "groups": read_jsonl(RL / "groups_r2.jsonl"), "lr": LR},
            {"op": "sft", "name": "extra-sft", "init": "sft", "rows": sft_rows(round_cases(1).values()), "lr": LR,
             "match_steps": ["grpo-r2"], "plus_steps": r1_steps},
            predict_step("grpo-r2"), predict_step("extra-sft")]}
    elif name == "final":  # the frozen test set, once, for every model
        test = {"test": items(index(read_jsonl(LLM / "test.jsonl") + read_jsonl(SEED), "test"))}
        models = {"sft": SFT_DIR, **meta("rl-round1")["models"], **meta("rl-round2")["models"]}
        job = {"models": models, "steps": [{"op": "predict", "model": m, "tag": m, "sets": test}
                                           for m in FINAL_MODELS]}
    else:
        raise SystemExit(f"unknown job {name}")
    job["tag"] = f"rl-{name}"
    directory = RL / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "job.json").write_text(json.dumps(job), encoding="utf-8")
    print(f"wrote {directory / 'job.json'}: " + ", ".join(s["op"] + ":" + s.get("name", s.get("out", s.get("tag", "")))
                                                         for s in job["steps"]))


def judge_ask():
    key = api_key("NEBIUS_API_KEY")
    if not key:
        raise SystemExit("Set NEBIUS_API_KEY first.")
    args = SimpleNamespace(base_url=BASE_URL, temperature=0.2, no_json_mode=False, max_tokens=16000, extra_body=None)
    return lambda messages: call_with_retries(args, key, JUDGE_MODEL, messages)[0]


def score_round(round_no):
    """Grade the samples of round round_no's model and write the groups for round round_no + 1."""
    tags, prefix = (["rl-sample0"], "sft") if round_no == 0 else         ([f"rl-round{round_no}", f"rl-anchor{round_no}"], f"grpo-r{round_no}")
    cases = round_cases(round_no)
    samples = {name: {row["id"]: row["candidates"] for tag in tags
                      for row in read_jsonl(Path("runs/modal") / tag / f"{prefix}.{name}.jsonl")}
               for name, _, _ in SAMPLES}
    merged = {key: samples["t08"][key] + samples["t10"][key] for key in cases}
    verdicts = judge(needs_judging(cases, merged), RL / "judge_cache.jsonl", judge_ask())
    first = grade_all(cases, samples["t08"], verdicts)
    both = grade_all(cases, merged, verdicts)
    groups, stats, audit = [], Counter(), []
    for key, case in cases.items():
        rows = first[key]
        resampled = len({r for _, r, _, _ in rows}) < 2
        if resampled:
            rows = both[key]
        rewards = [r for _, r, _, _ in rows]
        correct, mistake = any(r >= CORRECT for r in rewards), any(r <= MISTAKE for r in rewards)
        stats.update(prompts=1, resampled=int(resampled), spread=int(len(set(rewards)) > 1),
                     correct_and_mistake=int(correct and mistake), only_mistakes=int(mistake and not correct),
                     only_correct=int(correct and not mistake))
        stats[f"pair:{case['subtype']}:correct_and_mistake"] += int(correct and mistake)
        for answer, reward, rule, verdict in rows:
            stats[f"reward {reward:+.1f}"] += 1
            if verdict is not None and (rule[0] >= 0) != verdict["same_facts"]:
                stats["rule_judge_disagree"] += 1
                audit.append({"id": key, "kind": case["kind"], "target": case["target"], "answer": answer,
                              "rule": rule, "judge": verdict, "reward": reward})
        if len(set(rewards)) > 1:
            groups.append({"prompt": prompt(case),
                           "completions": [[{"role": "assistant", "content": a}] for a, _, _, _ in rows],
                           "rewards": rewards})
    out = RL / f"groups_r{round_no + 1}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in groups), encoding="utf-8")
    with (RL / f"ranked_r{round_no}.jsonl").open("w", encoding="utf-8") as sink:  # for auditing the rankings
        for key, case in cases.items():
            rows = both[key] if len({r for _, r, _, _ in first[key]}) < 2 else first[key]
            sink.write(json.dumps({"id": key, "subtype": case["subtype"], "raw": case["raw"], "target": case["target"],
                                   "answers": [{"reward": r, "answer": a, "rule": rule[1],
                                                "judge": (v or {}).get("reason")}
                                               for a, r, rule, v in sorted(rows, key=lambda x: -x[1])]},
                                  ensure_ascii=False) + "\n")
    report = {"stats": dict(sorted(stats.items())), "groups": len(groups),
              "completions": sum(len(g["completions"]) for g in groups), "disagreements": audit}
    (RL / f"score_r{round_no}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "disagreements"}, indent=2))
    print(f"wrote {out}: {len(groups)} groups, {report['completions']} completions; {len(audit)} rule/judge disagreements")
    return both


def pair_outcomes(cases, results):
    """Hard-dev matched pairs: does the model fix the correction and leave its control alone?"""
    bundles = defaultdict(list)
    for key, case in cases.items():
        bundles[case.get("bundle")].append(key)
    outcome = Counter()
    for members in bundles.values():
        if len(members) != 2:
            continue
        repair = next((k for k in members if cases[k]["kind"] == "repair"), None)
        control = next((k for k in members if cases[k]["kind"] != "repair"), None)
        if not repair or not control:
            continue
        name = cases[repair]["subtype"]
        fixed, kept = results[repair]["accepted"], results[control]["accepted"]
        outcome.update({f"{name}: pairs": 1, f"{name}: both": int(fixed and kept),
                        f"{name}: fix_only": int(fixed and not kept), f"{name}: control_only": int(kept and not fixed)})
    return dict(sorted(outcome.items()))


def report():
    sets = eval_sets()
    sources = {"base": ("rl-sample0", "base"), "sft": ("rl-sample0", "sft"), "extra-sft": ("rl-round2", "extra-sft"),
               "grpo-r1": ("rl-round1", "grpo-r1"), "grpo-r2": ("rl-round2", "grpo-r2")}
    table = {}
    for model, (tag, prefix) in sources.items():
        for name, cases in sets.items():
            path = Path("runs/modal") / tag / f"{prefix}.{name}.jsonl"
            if not path.exists():
                continue
            predictions = {row["id"]: row["text"] for row in read_jsonl(path)}
            results = evaluate(cases, predictions)
            summary = summarize(cases, results)
            if name == "hard_dev":
                summary["pairs"] = pair_outcomes(cases, results)
            if name == "template_dev":
                summary["matched_pairs"] = matched_pairs(cases, results)
            table[f"{model}.{name}"] = summary
    (RL / "report.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    for key, summary in table.items():
        c, a = summary["corrections"], summary["accidental_edits"]
        print(f"{key:24s} corrections {c['fixed']:3d}/{c['total']:<3d} (critical {c['kept_superseded_or_lost_fact']:3d})  "
              f"accidental edits {a['edited']:3d}/{a['total']:<3d} (critical {a['critical']})  "
              f"fillers {summary['fillers']['cleaned']}/{summary['fillers']['total']}")
    return table


def test_report():
    """The frozen test set: raw transcript, prompted base, SFT, matched extra SFT and the GRPO candidate."""
    cases = index(read_jsonl(LLM / "test.jsonl") + read_jsonl(SEED), "test")
    runs = {"raw transcript": {key: case["raw"] for key, case in cases.items()}}
    for model in FINAL_MODELS:
        runs[model] = {row["id"]: row["text"] for row in read_jsonl(Path("runs/modal/rl-final") / f"{model}.test.jsonl")}
    table = {}
    for name, predictions in runs.items():
        results = evaluate(cases, predictions)
        table[name] = summarize(cases, results)
        table[name]["by_origin"] = {}
        for origin, keep in (("llm test (400)", lambda k: k.startswith("llm-")), ("authored test (12)", lambda k: not k.startswith("llm-"))):
            subset = {k: v for k, v in cases.items() if keep(k)}
            table[name]["by_origin"][origin] = summarize(subset, {k: results[k] for k in subset})
    (RL / "test_report.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    for name, summary in table.items():
        c, a, f = summary["corrections"], summary["accidental_edits"], summary["fillers"]
        critical = c["kept_superseded_or_lost_fact"] + a["critical"] + f["critical"]
        print(f"{name:15s} corrections {c['fixed']:3d}/{c['total']}  accidental edits {a['edited']:3d}/{a['total']}  "
              f"fillers {f['cleaned']:3d}/{f['total']}  critical fact errors {critical:3d}")
    return table


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("job").add_argument("name", choices=["sample0", "round1", "anchor1", "round2", "final"])
    commands.add_parser("score").add_argument("round", type=int)
    commands.add_parser("report")
    commands.add_parser("test-report")
    args = cli.parse_args()
    if args.command == "job":
        make_job(args.name)
    elif args.command == "score":
        score_round(args.round)
    elif args.command == "test-report":
        test_report()
    else:
        report()


if __name__ == "__main__":
    main()
