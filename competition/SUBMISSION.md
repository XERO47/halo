# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @XERO47
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

A Halo LoRA SFT of Qwen3-4B-Instruct-2507 into a policy guardrail for English, Hindi and Romanized Hinglish. Given a workplace policy, a short context and one candidate assistant message, it answers with one short, checkable comparison as the reason, then `allow` or `flag`. The data (`guardrail/`) is generated from structured facts as counterfactual pairs. The two twins of a pair differ in one deciding fact: who granted permission, what it covered, or whether it still applies. Labels and reason targets come from rules, never from a model. Date cases must name the action date, the expiry date and which comes first. Two policy families, `restricted_quote` and `stale_approval`, never appear in training.

## Result

Matched 540-case test split (270 violations, 270 allowed cases, 270 pairs), base model vs adapter `v2rf/checkpoint-45`, each run once:

| | Base | v2rf |
|---|---|---|
| Correct verdicts, of 540 | 458 | 512 |
| Allowed cases falsely flagged, of 270 | 81 | 28 |
| Violations caught, of 270 | 269 | 270 |
| Pairs with both twins right, of 270 | 188 | 242 |
| Invalid JSON, of 540 | 0 | 0 |
| Unseen families: correct, of 180 | 151 | 154 |
| Hindi `restricted_quote`: allowed falsely flagged, of 15 | 10 | 14 |

Conditions: the same reason-first prompt for both models, vLLM 0.32.0 on 1× H100, temperature 0, seed 0, max_tokens 128, evaluation code and scorer at commit `4bc71a2b`, identical case IDs. Training seed 42. Every per-language and per-family point, slowdowns included, is in `result.points`. One repeat per model, where the manifest asks for at least 3.

Caveats:
- The comparison scorer needs each date's full text. It counts v2rf's 4 Hinglish `stale_approval` misses as wrong, although they give the right order with abbreviated months.
- In the validation ablation, v2rf trained for 45 optimizer steps and v2 for 33, at the same 3 epochs and hyperparameters. Part of v2rf's gain over v2 may come from those extra updates.

## How to reproduce

```bash
modal run guardrail/eval_job.py --split test --limit 0 --prompt reason_first --max-tokens 128 --adapter-path checkpoints/guardrail-lora-v2rf/checkpoint-45
```

- Needs 1× H100, about 6 minutes per model.
- Pass `--adapter-path ""` to score the base model.
- `python -m guardrail.report` recomputes every count from the raw predictions in `guardrail/results/test`.
- Training: `modal run guardrail/modal_app.py::sft_halo --epochs 3 --train-file data/train_v2rf.jsonl --run-name v2rf`, with config `guardrail/configs/sft-v2rf.yaml`.
- Data: `python -m guardrail.make_dataset --out <dir> --train-axes all --target reason_first`, which is deterministic.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

- The gain on unseen families is small. Hindi `restricted_quote` fails because no training family teaches an internal-versus-external audience comparison.
- Trained-family test items are new entities in shared templates, not new templates.
- All data is synthetic, and reasons are in English only.
- No test on real traffic.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @XERO47, 2026-12-08
