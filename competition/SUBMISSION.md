# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/Nemotron-Mini-4B-Instruct (revision 791833e92ebddb0bc2c1007f6d2b6764f886a2ae)
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @XERO47
- Branch of the public fork that holds the final code: `ink2tex` (https://github.com/XERO47/halo/tree/ink2tex)

## What changed and why

Ink2TeX teaches a text-only model to read handwriting. Nemotron-Mini-4B-Instruct gets pen trajectories as text, x,y
points on a 64 × 64 grid with "/" for each pen lift, and answers in LaTeX. The data is the Ink2TeX pilot:
- **Real:** every digit trajectory was handwritten by a person, from two CC BY 4.0 UCI datasets.
- **Synthetic:** a generator composes them into six layouts (`23`, `2^{3}`, `\frac{2}{3}`, `2-3`, `2+3`,
  `2\times 3`) and draws the operator strokes.
- **Bundles:** each group of six reuses the same ink, so only the arrangement tells the layouts apart.

Training is one Halo 1.3.0 LoRA SFT run: r 64, 3 epochs over 10,080 rows, 945 steps, 14 minutes on one H100 on
Modal. Nemotron's chat template closes no assistant turn, so the run sets `eos_token: <extra_id_1>`, the token that
opens the next turn. Halo's completion masking then trains each answer up to it, and generation stops there.

All code is in `ink2tex/`. The writeup and demo are at https://huggingface.co/spaces/hemlo231/ink2tex.

## Result

Normalized LaTeX exact match, deterministic scorer with no LLM judge, greedy decoding with 32 new tokens. Each split
has 600 rows in 100 bundles. Intervals resample bundles.

| | Base, zero-shot | Base, 6-shot | Fine-tuned |
|---|---:|---:|---:|
| Test (34 official test writers, sealed) | 0.0% | 0.0% | 90.8% (86.0–95.0) |
| Validation (7 held-out writers) | 0.0% | 0.0% | 95.0% (92.0–97.8) |

On test the fine-tuned model gets:
- the layout right on 99.8% of rows;
- all six layouts of a bundle right on 81.0%;
- well-formed LaTeX on 100%.

Its remaining errors are misread digits, concentrated on six writers who score between 50% and 72%. The base model
writes unrelated LaTeX zero-shot. Given six worked examples, it copies their digits.

Validation picked epoch 3 over epochs 1 and 2 (67.0% and 91.0%). The pick and the scorer were committed before the
test split was opened (`ink2tex/runs/freeze.json`).

## How to reproduce

```bash
python -m ink2tex.evaluate --split test --out /tmp/ink2tex/base && python -m ink2tex.evaluate --split test --adapter hemlo231/ink2tex-nemotron-mini-4b --out /tmp/ink2tex/finetuned
```

- **What it needs:** one H100 in the Halo 1.3.0 image. It downloads the base model at its pinned revision, the
  adapter and the dataset from the Hub.
- **Training:** `ink2tex/configs/sft.yaml` (`halo launch sft ink2tex/configs/sft.yaml -n 1`). As run, that was
  `python -m modal run ink2tex/modal_app.py::stage_c`.
- **Measured rerun:** the command ran in the Halo 1.3.0 image with eval seeds 1, 2 and 3 on both models. Greedy
  decoding gave identical results every time, 0.0% and 90.8%, in about 45 seconds per model
  (`ink2tex/runs/eval-command/`).
- **Recorded outputs:** every prediction, per-row score and report is in `ink2tex/runs/`.

## What it builds on

- [UJI Pen Characters v2](https://doi.org/10.24432/C5FG8S) and
  [Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K), UCI Machine Learning Repository,
  CC BY 4.0.
- The base model, nvidia/Nemotron-Mini-4B-Instruct, under the NVIDIA Community Model License.

## Limits

- **Synthetic composition:** the test measures new writers and new digit strings within the generator. It does not
  measure natural handwriting, where people join digits and write operators in their own way.
- **Narrow scope:** six layouts of two operands, each one or two digits long.
- **No natural-handwriting data yet:** a collection page and protocol are included
  (`competition/COLLECTION_PROTOCOL.md`), but no natural handwriting was collected before the cutoff.
