"""DPO from the original SFT checkpoint, judged against criteria fixed in docs/TRAINING.md before training.

  python -m dictation.dpo job sample      # SFT answers on the DPO prompts (greedy plus 16 samples)
  python -m modal run modal_app.py::steps --job runs/dpo/sample/job.json
  python -m dictation.dpo pairs           # grade, pick each rejected answer, write runs/dpo/pairs.jsonl
  python -m dictation.dpo job train       # DPO, then predictions on the dev sets only
  python -m dictation.dpo sanity          # pre-registered dev check; test2 stays closed if it fails
  python -m dictation.dpo job test        # test2 for SFT and DPO, the first test set for DPO
  python -m dictation.dpo verdict         # the three pre-registered criteria
"""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path

from .corpus import index, prompt, read_jsonl, validate
from .experiments import LLM, SEED, evaluate, items, summarize
from .reward import grade_all, judge, needs_judging
from .rl import SFT_DIR, SAMPLES, eval_sets, judge_ask, meta

DPO = Path("runs/dpo")
SETTINGS = {"lr": 1.0e-6, "beta": 0.1, "epochs": 2.0, "batch": 8}   # fixed before training
TARGET_REPAIRS, TARGET_CONTROLS = 200, 100
MISTAKE = -0.5


def dpo_cases():
    return index(read_jsonl(LLM / "dpo_prompts_train.jsonl"), "train")


def test2_cases():
    return index(read_jsonl(LLM / "test2.jsonl"), "test")


def regression_cases():
    return index(read_jsonl(LLM / "test.jsonl") + read_jsonl(SEED), "test")


def dev_sets():
    return {name: cases for name, cases in eval_sets().items() if name != "seed_dev"}


def make_job(name):
    names = ("sft_train", "grpo_prompts_train", "dev", "test", "rl_prompts_train", "dev_hard", "test2",
             "dpo_prompts_train")
    validate(read_jsonl(SEED) + [row for f in names for row in read_jsonl(LLM / f"{f}.jsonl")])
    if name == "sample":
        prompts = items(dpo_cases())
        steps = [{"op": "sample", "model": "sft", "items": prompts, "samples": 8, "temperature": t, "seed": seed,
                  "out": f"sft.{tag}"} for tag, t, seed in SAMPLES]
        steps.append({"op": "predict", "model": "sft", "tag": "sft", "sets": {"dpo": prompts}})
        job = {"models": {"sft": SFT_DIR}, "steps": steps}
    elif name == "train":
        pairs = read_jsonl(DPO / "pairs.jsonl")
        job = {"models": {"sft": SFT_DIR}, "steps": [
            {"op": "dpo", "name": "dpo", "init": "sft", "pairs": pairs, **SETTINGS},
            {"op": "predict", "model": "dpo", "tag": "dpo",
             "sets": {name: items(cases) for name, cases in dev_sets().items()}}]}
    elif name == "test":
        job = {"models": {"sft": SFT_DIR, "dpo": meta("dpo-train")["models"]["dpo"]}, "steps": [
            {"op": "predict", "model": "sft", "tag": "sft", "sets": {"test2": items(test2_cases())}},
            {"op": "predict", "model": "dpo", "tag": "dpo",
             "sets": {"test2": items(test2_cases()), "test": items(regression_cases())}}]}
    else:
        raise SystemExit(f"unknown job {name}")
    job["tag"] = f"dpo-{name}"
    directory = DPO / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "job.json").write_text(json.dumps(job), encoding="utf-8")
    print(f"wrote {directory / 'job.json'}")


# Removed by hand after auditing the first 300 pairs (implicit corrections only). In each, the writer's
# target drops content the speaker kept (who, what, the first clause) or the "correction" reads as
# reported history, so the chosen answer would teach deletion. Several rejected answers were better.
AUDIT_EXCLUDED = {
    "llm-dpo-00073", "llm-dpo-00207", "llm-dpo-00264", "llm-dpo-00364", "llm-dpo-00366",
    "llm-dpo-00368", "llm-dpo-00370", "llm-dpo-00373", "llm-dpo-00374", "llm-dpo-00375",
    "llm-dpo-00376", "llm-dpo-00378", "llm-dpo-00379", "llm-dpo-00380", "llm-dpo-00384",
}


def build_pairs():
    cases = {key: case for key, case in dpo_cases().items() if key not in AUDIT_EXCLUDED}
    directory = Path("runs/modal/dpo-sample")
    greedy = {row["id"]: row["text"] for row in read_jsonl(directory / "sft.dpo.jsonl")}
    sampled = {key: [] for key in cases}
    for tag, _, _ in SAMPLES:
        for row in read_jsonl(directory / f"sft.{tag}.jsonl"):
            if row["id"] in sampled:
                sampled[row["id"]] += row["candidates"]
    answers = {key: [greedy[key]] + sampled[key] for key in cases}
    written = {key: [case["wrong"]] for key, case in cases.items() if case.get("wrong")}
    verdicts = judge(needs_judging(cases, answers) + needs_judging(cases, written), DPO / "judge_cache.jsonl",
                     judge_ask())
    graded = grade_all(cases, answers, verdicts)
    graded_written = grade_all(cases, written, verdicts)
    candidates, stats = [], Counter()
    for key, case in cases.items():
        counts = Counter(a.strip() for a in answers[key] if a.strip())
        wrong = [(a, r) for a, r, _, _ in graded[key] if r <= MISTAKE]
        source = None
        if wrong:
            # The greedy answer is what the model actually says; otherwise its most frequent sampled mistake.
            greedy_wrong = [a for a, _ in wrong if a == greedy[key].strip()]
            rejected = greedy_wrong[0] if greedy_wrong else max(wrong, key=lambda x: (counts[x[0]], -x[1]))[0]
            source = "greedy mistake" if greedy_wrong else "sampled mistake"
        else:
            usable = [a for a, r, _, _ in graded_written.get(key, []) if r <= MISTAKE]
            if usable:
                rejected, source = usable[0], "written mistake"
        stats[f"{case['kind'] if case['kind'] == 'repair' else 'control'}: {source or 'no usable rejected'}"] += 1
        if source:
            candidates.append((case, rejected, source))
    order = {"greedy mistake": 0, "sampled mistake": 1, "written mistake": 2}
    candidates.sort(key=lambda x: (order[x[2]], x[0]["id"]))
    picked, have = [], Counter()
    for case, rejected, source in candidates:
        side = "repair" if case["kind"] == "repair" else "control"
        if have[side] < (TARGET_REPAIRS if side == "repair" else TARGET_CONTROLS):
            have[side] += 1
            picked.append((case, rejected, source))
    rows = [{"prompt": prompt(case), "chosen": [{"role": "assistant", "content": case["target"]}],
             "rejected": [{"role": "assistant", "content": rejected}]} for case, rejected, _ in picked]
    DPO.mkdir(parents=True, exist_ok=True)
    (DPO / "pairs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    audit = [{"id": c["id"], "subtype": c["subtype"], "source": s, "raw": c["raw"], "chosen": c["target"],
              "rejected": r} for c, r, s in picked]
    (DPO / "pairs_audit.jsonl").write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in audit),
                                           encoding="utf-8")
    summary = {"available": dict(sorted(stats.items())), "picked": dict(have),
               "picked_by_source": dict(Counter(s for _, _, s in picked)),
               "picked_by_subtype": dict(Counter(c["subtype"] for c, _, _ in picked)),
               "greedy_accuracy_on_dpo_prompts": sum(r == 1.0 for key in cases for a, r, _, _ in graded[key]
                                                     if a == greedy[key].strip()) / len(cases)}
    (DPO / "pairs_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {DPO / 'pairs.jsonl'}: {len(rows)} pairs")


def load(tag, prefix, name):
    return {row["id"]: row["text"] for row in read_jsonl(Path("runs/modal") / tag / f"{prefix}.{name}.jsonl")}


def sanity():
    sets = dev_sets()
    ok = True
    for name, cases in sets.items():
        sft = summarize(cases, evaluate(cases, load("rl-sample0", "sft", name)))
        dpo = summarize(cases, evaluate(cases, load("dpo-train", "dpo", name)))
        print(f"{name:13s} SFT corrections {sft['corrections']['fixed']}/{sft['corrections']['total']}, "
              f"edits {sft['accidental_edits']['edited']}/{sft['accidental_edits']['total']} | "
              f"DPO corrections {dpo['corrections']['fixed']}/{dpo['corrections']['total']}, "
              f"edits {dpo['accidental_edits']['edited']}/{dpo['accidental_edits']['total']}")
        if name == "dev" and dpo["accidental_edits"]["edited"] > sft["accidental_edits"]["edited"] + 5:
            ok = False
    print("pre-registered dev check:", "PASS, test2 may be opened" if ok else "FAIL, report without opening test2")
    return ok


def mcnemar(first, second):
    """Exact two-sided McNemar test on paired booleans: (only first right, only second right, p)."""
    x = sum(a and not b for a, b in zip(first, second))
    y = sum(b and not a for a, b in zip(first, second))
    n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)
    return x, y, p


def verdict():
    out = {}
    for name, cases, sft_src, dpo_src in (
        ("test2", test2_cases(), ("dpo-test", "sft", "test2"), ("dpo-test", "dpo", "test2")),
        ("regression suite", regression_cases(), ("rl-final", "sft", "test"), ("dpo-test", "dpo", "test")),
    ):
        results = {m: evaluate(cases, load(*src)) for m, src in (("sft", sft_src), ("dpo", dpo_src))}
        summary = {m: summarize(cases, r) for m, r in results.items()}
        repairs = [k for k, c in cases.items() if c["kind"] == "repair"]
        only_dpo, only_sft, p = mcnemar([results["dpo"][k]["accepted"] for k in repairs],
                                        [results["sft"][k]["accepted"] for k in repairs])
        out[name] = {"summary": summary, "corrections_only_dpo": only_dpo, "corrections_only_sft": only_sft, "p": p}
        for m in ("sft", "dpo"):
            s = summary[m]
            critical = (s["corrections"]["kept_superseded_or_lost_fact"] + s["accidental_edits"]["critical"]
                        + s["fillers"]["critical"])
            print(f"{name:17s} {m}: corrections {s['corrections']['fixed']}/{s['corrections']['total']} "
                  f"(untouched {s['corrections']['left_unedited']}), accidental edits "
                  f"{s['accidental_edits']['edited']}/{s['accidental_edits']['total']}, fillers "
                  f"{s['fillers']['cleaned']}/{s['fillers']['total']}, critical {critical}")
        print(f"{name:17s} corrections only DPO right {only_dpo}, only SFT right {only_sft}, p = {p:.4f}")
    t2, reg = out["test2"], out["regression suite"]
    edits = lambda part, m: part["summary"][m]["accidental_edits"]["edited"]
    criteria = {
        "1. test2 corrections: DPO > SFT, p < 0.05": t2["corrections_only_dpo"] > t2["corrections_only_sft"] and t2["p"] < 0.05,
        "2. test2 accidental edits <= SFT + 2": edits(t2, "dpo") <= edits(t2, "sft") + 2,
        "3. regression suite: corrections not significantly worse, edits <= SFT + 2":
            not (reg["corrections_only_sft"] > reg["corrections_only_dpo"] and reg["p"] < 0.05)
            and edits(reg, "dpo") <= edits(reg, "sft") + 2,
    }
    for line, passed in criteria.items():
        print(("PASS " if passed else "FAIL ") + line)
    print("WIN" if all(criteria.values()) else "NOT A WIN")
    out["criteria"] = criteria
    (DPO / "verdict.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("job").add_argument("name", choices=["sample", "train", "test"])
    for name in ("pairs", "sanity", "verdict"):
        commands.add_parser(name)
    args = cli.parse_args()
    {"job": lambda: make_job(args.name), "pairs": build_pairs, "sanity": sanity, "verdict": verdict}[args.command]()


if __name__ == "__main__":
    main()
