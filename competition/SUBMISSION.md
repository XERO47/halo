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

Nemotron-Mini-4B-Instruct cannot see images. Ink2TeX hands it handwriting as text, the pen's x,y points on a 64 × 64
grid with "/" at each pen lift, and asks for LaTeX: it must rebuild the digits and the layout (superscript, fraction
bar, operator) from numbers alone. The base model scores 0%.

- **Data:** real handwritten digit and symbol strokes from two CC BY 4.0 UCI datasets, composed by a generator into
  layouts (`23`, `2^{3}`, `\frac{2}{3}`, `2-3`, `2+3`, `2\times 3`, and `2.3`, `2<3`, `2>3`, `2:3`, `23\%`,
  `(2+3)`). The arrangements and some operator strokes are synthetic; the ink is human.
- **Training:** Halo 1.3.0 LoRA SFT (r 64) on one H100 on Modal. The submitted model (v2) trains 2 epochs on the
  dataset's `full` subset, 36,528 rows covering every eligible training digit; v1 used a 10,080-row pilot.
- **Masking fix:** Nemotron's chat template closes no assistant turn, so the run sets `eos_token: <extra_id_1>`, the
  token that opens the next turn. Halo then trains each answer up to it, and generation stops there.

All code is in `ink2tex/`. Writeup: https://huggingface.co/spaces/hemlo231/ink2tex. Live demo on Modal, linked there.

## Result

Normalized LaTeX exact match on the pilot test file (600 rows, 34 unseen writers), deterministic scorer, no LLM
judge, greedy decoding, 1× H100, seed 42, 3 eval repeats (identical): **base 0.0 → v2 0.965** (95% CI 0.933–0.988).

| | Base, zero-shot | Base, 6-shot | v1 (pilot) | **v2 (submitted)** |
|---|---:|---:|---:|---:|
| Pilot test exact | 0.0 | 0.0 | 0.9083 | **0.965** |
| Symbol test exact (420 rows, 20 unseen writers) | | | | **0.8929** |

- v2 beats v1 on the same rows by 0.0567 (paired 95% CI 0.025–0.0933).
- v2 gets the layout right on 0.9983 of rows, the digits on 0.9667, and all six layouts of a group on 0.91; CER 0.0082.
- By layout 0.96 to 0.98; UJI writers 0.952, PenDigits writers 0.9837.
- Validation chose epoch 2 (0.98 against 0.9767). The choice was frozen (`ink2tex/runs/freeze-full.json`) before v2's
  test files were scored once. The pilot test had been opened for v1 (`ink2tex/runs/freeze.json`); no v2 decision used it.

## How to reproduce

```bash
python -m ink2tex.evaluate --split test --out /tmp/ink2tex/base && python -m ink2tex.evaluate --split test --adapter hemlo231/ink2tex-nemotron-mini-4b --out /tmp/ink2tex/finetuned
```

- **What it needs:** one H100 in the Halo 1.3.0 image, about 3 minutes. It downloads the base model at its pinned
  revision, the adapter and the dataset from the Hub.
- **Training:** `ink2tex/configs/sft-full.yaml` (`halo launch sft ink2tex/configs/sft-full.yaml -n 1`). As run, that was
  `python -m modal run ink2tex/modal_app.py::stage_c_full`.
- **Measured rerun:** the eval command ran in the Halo 1.3.0 image with seeds 1, 2 and 3 on both models; greedy decoding
  gave 0.0 and 0.965 every time (`ink2tex/runs/eval-command-v2/`).
- **Recorded outputs:** every prediction, per-row score and report is in `ink2tex/runs/`.

## What it builds on

- [UJI Pen Characters v2](https://doi.org/10.24432/C5FG8S) and
  [Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K), UCI Machine Learning Repository,
  CC BY 4.0.
- The base model, nvidia/Nemotron-Mini-4B-Instruct, under the NVIDIA Community Model License.
- The live demo's experimental operator round, not part of any result, also learned from the
  [HWRT database](https://doi.org/10.5281/zenodo.50022) (ODbL 1.0); its weights are not released.

## Limits

- **Synthetic composition:** the tests measure new writers and new digit strings within the generator, not natural
  handwriting, where people join digits and write operators in their own way.
- **Narrow scope:** two operands of one or two digits; symbol layouts come from UJI writers only.
- **No natural-handwriting data yet:** a collection page and protocol are included
  (`competition/COLLECTION_PROTOCOL.md`), but nothing was collected before the cutoff.

## Acknowledgment

- Rules read and accepted by: @XERO47, 2026-12-08
