# Ink2TeX natural-handwriting collection protocol

The pilot measures transfer to new writers and new digit strings, but its expressions are composed from isolated
digits with drawn operators. This protocol collects 100–200 expressions written in one go, to measure how far that
result carries to natural handwriting. It had not been run when this submission was handed in, so no claim about
natural handwriting is made yet.

## What contributors do

1. Open the **Contribute handwriting** tab of the Ink2TeX Space and tick the consent box. The samples may be
   published under CC BY 4.0.
2. Write the expression shown, in their own style, with a pen, finger or mouse, and save it. Repeat for 10–20
   expressions. "Another expression" skips one.
3. Export the samples as JSONL and send the file. Nothing is uploaded by the page.

Each line holds the prompt (`target`), the encoded ink the model reads (`ink`), the raw canvas points (`strokes`),
the pointer type, a random contributor ID kept in the browser, the consent string and the date. No name, account,
timing or device identifier is recorded.

## Prompts

The page draws from 24 prompts. 19 are the six trained layouts with operands of one or two digits. Five go beyond
them: a three-digit numerator (`\frac{100}{7}`), chained operators (`9-4+1`, `2\times 3\times 4`), and sums of
powers and of fractions. They measure the trained layouts written naturally and, separately, how the model fails
outside them.

## Target size and balance

- 10–20 contributors, 10–20 samples each, 100–200 in all; no contributor above 20% of the set.
- At least 60% of the samples are from the six trained layouts, so the in-scope accuracy has a usable interval.
- Mixed input devices; the pointer field records which.

## Scoring

The same deterministic scorer as the pilot (`ink2tex/latex_eval.py`), run once on the frozen model, with no LLM
judge. Results are reported separately for the trained layouts and for the out-of-scope prompts, with intervals that
resample contributors, since each contributor's samples share a hand.

## Data handling

The collected set is evaluation-only: it is never trained on, and it is kept apart from the pilot splits. Samples
from a contributor who withdraws are deleted before release. Release follows the same card format as the pilot, with
the contributor count and devices described.
