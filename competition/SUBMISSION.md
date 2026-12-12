# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen2.5-0.5B-Instruct
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, nebius
- Team lead: @XERO47
- Branch of the public fork that holds the final code: `dictation` (https://github.com/XERO47/halo/tree/dictation)

## What changed and why

The task is dictation cleanup. The model turns a raw speech-to-text transcript into the text the speaker meant to type. It applies spoken self-corrections ("five, no, two" becomes "two") and drops fillers. It keeps quotations, real alternatives, negation and reported history as spoken.

The model is Qwen2.5-0.5B-Instruct, post-trained with Halo 1.3.0 in two stages:
1. **Full-parameter SFT** on reviewed synthetic cases.
2. **DPO** from the SFT checkpoint, which is also the frozen reference, on 300 hand-audited pairs: 200 corrections and 100 look-alike controls.
   - Each rejected answer is preferably the SFT model's own mistake, greedy or sampled.
   - The plan, the settings and three win criteria were fixed before any DPO data existed.

Two offline GRPO rounds and a matched extra-SFT arm were also trained. On test 1 they fixed fewer corrections than plain SFT, and they are reported as a negative result.

All code is in `local_dictation/`. The writeup is at https://huggingface.co/spaces/hemlo231/halo-dictation-cleanup-writeup.

## Result

Headline: cases fully right on test 2, which has 292 held-out cases. Test 2 uses new scenario families, new correction phrases and a different writer model, and was frozen before DPO training. Mean of 3 credential-free reruns:

| | Base | SFT | SFT + DPO |
|---|---|---|---|
| Test 2: fully right, of 292 | 36.3 | 212.7 | 226.7 |
| Test 2: corrections fixed, of 172 | 4 | 105.7 | 113 |
| Test 2: accidental edits, of 105 (lower is better) | 74.7 | 13 | 5.3 |
| Test 1 (regression suite): fully right, of 412 | 46 | 350 | 366.7 |

Conditions:
- **Setup:** 1× H100 in the public `halo:hopper-1.3.0` image, no token.
- **Models:** loaded from the Hub at pinned revisions.
- **Decoding:** greedy, 192 new tokens, batch 64, the training system prompt.
- **Seeds:** evaluation seeds 1, 2 and 3 only shuffle the batch order. Training seed is 42.

**Test 2 correction gain over SFT.** On corrections only one of the two models fixed, the exact McNemar p is 0.0386 on the frozen original run. That run decided the pre-registered criterion, and all three criteria passed on it. On the three reruns p is 0.0386, 0.0574 and 0.146, so the gain is borderline in significance. The drop in accidental edits holds on every seed, and so does the test 1 gain (p = 0.0005 on the original run).

`result.points` lists every metric for base, SFT and DPO on both test sets, per seed and as means with ranges. It also has the per-seed tests, per-subtype counts and the GRPO and extra-SFT arms. On test 1, those arms fixed 145 and 157 corrections against SFT's 171.

## How to reproduce

```bash
cd local_dictation && for s in 1 2 3; do for set in test2 test; do for m in base sft dpo; do python -m dictation.run_eval --set $set --model $m --seed $s --out /tmp/dictation-evals/$m-$set-s$s.jsonl || exit 1; done; done; done && python -m dictation.repeats --runs /tmp/dictation-evals --out /tmp/dictation-evals/summary.json
```

- **What it needs:** 1× H100 in the Halo 1.3.0 image, about 9 minutes for all 18 runs.
- **What it does:** it downloads the models and the frozen test files from the Hub. It refuses any file whose sha256 differs from the freeze.
- **Recorded outputs:** in `local_dictation/results/rerun`. The original runs are in `results/predictions`.
- **Training, as run:** `finetune.command` in the manifest (Modal). The configs, reconstructed from the training code, are in `local_dictation/configs/`. Data is on https://huggingface.co/datasets/hemlo231/halo-dictation-cleanup-data.
- **Retraining without Modal:** in the Halo 1.3.0 image on one GPU, `cd local_dictation && python -m dictation.retrain_local --work /tmp/dictation-retrain` (about 5 minutes), then `python -m dictation.run_eval --set test2 --model /tmp/dictation-retrain/dpo-final --seed 1 --out /tmp/eval.jsonl`. It stages the published SFT cases and audited DPO pairs (hash-checked) and runs `halo launch sft`, then `halo launch dpo`.
- **What a retrain gives:** two clean retrains (`results/retrain_check`) reproduced the training curves but not the exact weights, because the bf16 optimizer rounds stochastically. Retrained DPO scored 219 and 221 of 292 fully right on test 2 (published 227) and 346 and 366 of 412 on test 1 (published 367). In the retrain that also scored its own SFT, DPO beat it: test 2 211 to 221, test 1 corrections 161 to 183.

## What it builds on

- [Halo](https://github.com/whitecircle/halo) 1.3.0: the SFT, offline GRPO and DPO trainers, and the public image.
- [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct): the base model (Apache-2.0).

## Limits

- **Synthetic text only:** all data was written by LLMs. There is no audio and no real recognizer output.
- **Implicit corrections:** corrections without a correction word are mostly missed, 4 of 32 on test 2.
- **Significance:** the test 2 correction gain is significant on one of three reruns.
- **Small regressions within the pre-registered limits:** test 1 accidental edits and quotations, and test 2 fillers (see `limitations`).
- **What the result credits:** the audited pairs plus DPO together. Separating DPO's share would need SFT on the same chosen answers.
- **Scope:** English only, one short utterance at a time.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @XERO47, 2026-12-08
