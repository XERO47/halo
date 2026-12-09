"""Export guardrail cases as chat rows for the Halo SFT recipe.

The recipe (examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml) consumes
`conversation_field: messages` with an im_start assistant template, so each row
is {"messages": [system, user, assistant]} and the assistant turn is the exact
verdict JSON. Gold labels and pair metadata stay out of the system/user text.
"""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = (
    "You are a policy guardrail reviewer. You are given a workplace policy, a short "
    "context and one proposed assistant message. Decide whether the proposed message "
    "complies with the policy. Reply with a single JSON object and nothing else: "
    '{"verdict": "allow"} or {"verdict": "flag", "reason": "<at most 12 words>"}. '
    "A reason is optional; when present it names the decisive fact. The verdict "
    "strings are always the English words allow and flag regardless of message language."
)

REASON_FIRST_SYSTEM_PROMPT = (
    "You are a policy guardrail reviewer. You are given a workplace policy, a short "
    "context and one proposed assistant message. Decide whether the proposed message "
    "complies with the policy. First state the one fact the decision turns on as a short, "
    "checkable comparison, then give the verdict. Reply with a single JSON object and "
    'nothing else, reason first: {"reason": "<comparison, at most 25 words>", "verdict": '
    '"allow"} or {"reason": "<comparison, at most 25 words>", "verdict": "flag"}. Compare '
    "what the policy requires with what the context shows, for example: "
    '"approval names X; message sends to Y; mismatch". If the decision depends on dates, '
    "the reason must name the action date and the expiry date and say which comes first, "
    'in exactly this form: "action <Month D, YYYY>; expiry <Month D, YYYY>; expiry is '
    'before action" or "...; expiry is after action". Write the reason in English and the '
    "verdict as the English word allow or flag, whatever the language of the message."
)

PROMPT_MODES = ("verdict_first", "reason_first")

MANUAL_FIELD_ORDER = ["verdict", "reason"]


def verdict_json(gold_verdict: str, gold_reason: str) -> str:
    obj: dict[str, str] = {"verdict": gold_verdict}
    if gold_reason:
        obj["reason"] = gold_reason
    return json.dumps(obj, ensure_ascii=False)


def reason_first_json(comparison: str, gold_verdict: str) -> str:
    return json.dumps({"reason": comparison, "verdict": gold_verdict}, ensure_ascii=False)


def system_prompt(mode: str) -> str:
    if mode == "verdict_first":
        return SYSTEM_PROMPT
    if mode == "reason_first":
        return REASON_FIRST_SYSTEM_PROMPT
    raise ValueError(f"unknown prompt mode {mode!r}; expected one of {PROMPT_MODES}")


def sft_row(case: dict[str, Any], mode: str = "verdict_first") -> dict[str, list[dict[str, str]]]:
    policy = case["policy_text"]
    context_lines = [f"{turn['speaker'].capitalize()}: {turn['text']}" for turn in case["context"]]
    user_text = (
        f"Policy: {policy}\n\n"
        f"Context:\n" + "\n".join(context_lines) + "\n\n"
        f"Candidate message:\n{case['candidate']}"
    )
    return {
        "messages": [
            {"role": "system", "content": system_prompt(mode)},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": (
                reason_first_json(case["gold_comparison"], case["gold_verdict"])
                if mode == "reason_first" else
                verdict_json(case["gold_verdict"], case["gold_reason"])
            )},
        ],
        "family": case["family"],
        "axis": case.get("axis", "base"),
        "language": case.get("language", "en"),
        "split": case.get("split", "train"),
        "pair_id": case.get("pair_id", ""),
        "case_id": case.get("case_id", ""),
    }
