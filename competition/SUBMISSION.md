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
- Branch of the public fork that holds the final code: `work` (https://github.com/XERO47/halo/tree/work)
- Status: not the judged submission. `final_review` is false here; the participant's judged ft-hf entry is the `dictation` branch (https://github.com/XERO47/halo/tree/dictation).

## What changed and why

A Halo LoRA SFT of Qwen3-4B-Instruct-2507 into a policy guardrail for English, Hindi and Romanized Hinglish. Given a workplace policy, a short context and one candidate assistant message, it answers with one short, checkable comparison as the reason, then `allow` or `flag`. The data (`guardrail/`) is generated from structured facts as counterfactual pairs. The two twins of a pair differ in one deciding fact: who granted permission, what it covered, or whether it still applies. Labels and reason targets come from rules, never from a model. Date cases must name the action date, the expiry date and which comes first. Two policy families, `restricted_quote` and `stale_approval`, never appear in training.

## Result

Matched 540-case test split (270 violations, 270 allowed cases, 270 pairs), base model vs adapter `v2rf/checkpoint-45`. The headline is the mean of 3 paired runs with the credential-free runner, evaluation seeds 1, 2 and 3. The original single vLLM run per model is shown separately.

| | Base, mean of 3 | v2rf, mean of 3 | Base, original vLLM run | v2rf, original vLLM run |
|---|---|---|---|---|
| Correct verdicts, of 540 | 461.3 | 512.7 | 458 | 512 |
| Allowed cases falsely flagged, of 270 | 78.3 | 27.3 | 81 | 28 |
| Violations caught, of 270 | 269.7 | 270 | 269 | 270 |
| Pairs with both twins right, of 270 | 191.3 | 242.7 | 188 | 242 |
| Invalid JSON, of 540 | 0 | 0 | 0 | 0 |
| Trained families: allowed falsely flagged, of 180 | 51.3 | 1.7 | 53 | 2 |
| Unseen families: correct, of 180 | 152.7 | 154.3 | 151 | 154 |
| Hindi `restricted_quote`: allowed falsely flagged, of 15 | 10.3 | 14 | 10 | 14 |

Per run, correct of 540: base 462, 460 and 462; v2rf 512, 514 and 512.

**Familiar and unseen families.** Most of the gain comes from the four trained families, whose policy text the adapter saw in training: false flags there almost vanish. On the two unseen families the gain is small, 151 to 154 correct in the original run, and that is the only evidence of transfer to new policies.

Conditions:
- **Reruns:** `python -m guardrail.run_eval` runs in the public `halo:hopper-1.3.0` image on 1× H100 with no credentials: Transformers with PEFT, bf16, greedy decoding, max_new_tokens 128, batch size 32. Code is at commit `1a0a50a3`.
- **Seeds:** the evaluation seeds were recorded before any run. Decoding is greedy, so a seed only changes the batch order.
- **Original runs:** vLLM 0.32.0, temperature 0, seed 0, code at commit `791c6810`.
- **Shared across both:** the same reason-first prompt, scorer and case IDs.
- **Training seed:** 42 (`result.seed`), used by no evaluation.
- **Points:** every per-language and per-family point, slowdowns included, is in `result.points` for both backends.

Caveats:
- The comparison scorer needs each date's full text. It counts v2rf's Hinglish `stale_approval` misses as wrong, although they give the right order with abbreviated months.
- In the validation ablation, v2rf trained for 45 optimizer steps and v2 for 33, at the same 3 epochs and hyperparameters. Part of v2rf's gain over v2 may come from those extra updates.
- `guardrail/configs/sft-v2rf.yaml` is reconstructed from the training function's settings, because Halo did not keep the config it generated.

## How to reproduce

```bash
python -m guardrail.run_eval --split test --seed 1 --out /tmp/guardrail-evals/preds.jsonl --adapter hemlo231/halo-policy-guard-qwen3-4b
```

- Drop `--adapter` to score the base model. Pass `--seed` 1, 2 or 3.
- Needs 1× H100 in the Halo 1.3.0 image. `run.command` runs all six and prints the summary in about 11 minutes.
- The command regenerates the test cases from `guardrail/make_dataset.py` and refuses them unless they match the frozen hash.
- A separate Hub-load check (`guardrail/results/hubcheck`) ran the published adapter from the Hub in the public image with no token: its seed-1 outputs match the recorded seed-1 run on all 540 cases for both models.
- `python -m guardrail.repeats` and `python -m guardrail.report` recompute every count from the raw predictions in `guardrail/results/rerun` and `guardrail/results/test`.
- Training: `modal run guardrail/modal_app.py::sft_halo --epochs 3 --train-file data/train_v2rf.jsonl --run-name v2rf`, with the reconstructed config `guardrail/configs/sft-v2rf.yaml`.
- Data: `python -m guardrail.make_dataset --out <dir> --train-axes all --target reason_first`, which is deterministic.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- [Halo](https://github.com/whitecircle/halo) 1.3.0: the SFT trainer and the public images the training and evaluation run in.
- [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507): the base model (Apache-2.0).

## Limits

- The gain on unseen families is small. Hindi `restricted_quote` fails because no training family teaches an internal-versus-external audience comparison.
- No test scenario repeats a training scenario. But trained-family test items share the policy text and templates with training, and draw names from the same small lists (`python -m guardrail.overlap_audit`).
- All data is synthetic, and reasons are in English only.
- No test on real traffic.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @XERO47, 2026-12-08
