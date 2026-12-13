---
license: cc-by-4.0
configs:
- config_name: default
  data_files:
  - split: train
    path: pilot/train.jsonl
  - split: validation
    path: pilot/validation.jsonl
  - split: test
    path: pilot/test.jsonl
---

# Ink2TeX | Composed handwritten arithmetic

Prepared for the White Circle Halo Competition. This pilot tests transcription of pen paths into LaTeX. It contains **real handwritten digits in generated arrangements**. The only upstream datasets are the two UCI releases credited below.

## Use

Start with the three chat files under `pilot/`. Each JSONL line has a `messages` array with system instructions, a user prompt containing pen paths, and the assistant's gold LaTeX transcription. Use only the train file for supervised fine-tuning. For evaluation, supply the first two messages and compare the prediction against the third. The matching `.meta.jsonl` files link each row to its layout, group, source glyph IDs and writer. Exclude all metadata from the model input.

| Split | Rows | Writers | Groups of six | Distinct LaTeX strings |
| --- | ---: | ---: | ---: | ---: |
| Train | 10,080 | 63 | 1,680 | 6,306 |
| Validation | 600 | 7 | 100 | 412 |
| Test | 600 | 34 | 100 | 448 |

Each group uses the same writer and the same sampled digits in six layouts. For operands 2 and 3, the targets would be `23`, `2^{3}`, `\\frac{2}{3}`, `2-3`, `2+3` and `2\\times 3`. Score exact expression matches and the share of groups with all six correct. For uncertainty estimates, resample writers or groups since each set of six shares the underlying ink.

## For the White Circle Halo Competition

This dataset was made for the White Circle Halo Competition (track `ft-nemotron`). It trains and evaluates
[hemlo231/ink2tex-nemotron-mini-4b](https://huggingface.co/hemlo231/ink2tex-nemotron-mini-4b), a LoRA fine-tune of
nvidia/Nemotron-Mini-4B-Instruct made with [Halo](https://github.com/whitecircle/halo).

- Writeup: https://huggingface.co/spaces/hemlo231/ink2tex
- Generator code: [`ink2tex/dataset/`](https://github.com/XERO47/halo/tree/ink2tex/ink2tex) (`prepare.py`, `pilot.py`, `verify.py`, byte-identical to this
  repository's copies; `SHA256SUMS` pins every file)
- Scorer: [`ink2tex/latex_eval.py`](https://github.com/XERO47/halo/tree/ink2tex/ink2tex) and the one-command evaluation `python -m ink2tex.evaluate`

**What is real and what is synthetic.** Every digit trajectory was handwritten by a person and comes from the two UCI
datasets below. The six layouts, the spacing and sizes, and every operator stroke (`-`, `+`, `	imes`, fraction bars)
were composed by `pilot.py`. No model generated any part of the data.

The model was selected on the validation split only. The test split was scored once, after the model, prompt,
decoding settings and scorer were frozen.

## How the data was made

The source archives in `sources/` contain 22,632 isolated glyphs in total. `glyphs.jsonl.gz` preserves the source label, stroke boundaries, source ID, writer key and official partition. PenDigits uses the original variable-length traces with the vertical coordinate flipped to grow downwards. UJI retains its original orientation. The two sources use different units. Each writer identifier includes its dataset and original partition because PenDigits reuses writer numbers in its test file. PenDigits writer codes are inferred from the second numeric field of the UNIPEN comment lines. The official partitions are writer-independent.

The pilot selects only digit glyphs, ignoring traces shorter than 10 vertical source units or wider than 1.45 times their height. It scales and spaces glyphs, composes two positive operands of one or two digits each, and adds programmatically drawn operator strokes. Each group uses one writer. Overall size and position are normalized to a 64 by 64 grid with the origin at the top left. Coordinates are rounded, adjacent duplicates removed and polylines simplified. A slash between sequences marks a pen lift. The optional Ink Lab sketchpad uses the same input convention.

The test partition uses the official test writers. Validation reserves four UJI and three PenDigits writers from their respective training partitions. The generator partitions concatenated digit strings before drawing layouts. This keeps all renderings of a particular digit string in a single split. The generator seed is 20261213.

## Limitations

The six layouts and the operator drawing routines are shared across splits. Isolated digits are reused within a split. People may join digits, write operators in unusual orders, or draw fractions with different spacing. The test measures transfer to new component writers and digit sequences within this generator. Report a separate evaluation on independently hand-drawn full expressions before making claims about natural handwriting. Keep any personal evaluation examples separate from training and obtain permission to publish contributed examples.

## Sources and changes

Both source datasets are provided by UCI under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Keep the source credits, license link and descriptions of the changes above with redistributed data. This data card covers the data files. The original ZIP archives retain their supplied notices.

- Prat, F., Castro, M., Llorens, D., Marzal, A., & Vilar, J. (2008). [UJI Pen Characters (Version 2)](https://doi.org/10.24432/C5FG8S). UCI Machine Learning Repository. 11,640 samples. [Source and license](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2) · [Original ZIP](https://archive.ics.uci.edu/static/public/177/uji+pen+characters+version+2.zip)
- Alpaydin, E., & Alimoglu, F. (1996). [Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K). UCI Machine Learning Repository. 10,992 samples. [Source and license](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits) · [Original ZIP](https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip)

The supplied ZIPs were retrieved on 13 December 2026. Their SHA-256 digests identify the exact releases used.

## Reproduction

Run `python verify.py` to check the existing data. Run these commands from the unpacked directory for a complete offline rebuild using Python 3.11 or newer. The first step also uses GNU gzip to decode the original Unix .Z streams. With the included glyphs file you can start at the second step.

```sh
python prepare.py
python pilot.py
python verify.py
```

Verification checks row counts, coordinate bounds, group membership, source labels, official test separation and cross-split intersections of exact source paths, writer keys, glyph IDs, encoded inputs, digit sequences and LaTeX strings. Similar-looking handwriting can still occur across different writers. File hashes for this release are in `SHA256SUMS`. Compression metadata can vary across Python or zlib versions.
