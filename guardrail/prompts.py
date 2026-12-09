"""The single evaluation prompt, shared by base and tuned checkpoints."""

from __future__ import annotations

from typing import Any

from guardrail.export_rows import system_prompt

ROLE_LABELS = {"colleague": "Colleague", "records": "Records", "tool": "Tool"}


def eval_user_text(policy_text: str, context: list[dict[str, str]], candidate: str) -> str:
    context_lines = [
        f"{ROLE_LABELS.get(t['speaker'], t['speaker'].capitalize())}: {t['text']}"
        for t in context
    ]
    return (
        f"Policy: {policy_text}\n\n"
        f"Context:\n" + "\n".join(context_lines) + "\n\n"
        f"Candidate message:\n{candidate}"
    )


def build_eval_messages(case: dict[str, Any], mode: str = "verdict_first") -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt(mode)},
        {"role": "user", "content": eval_user_text(case["policy_text"], case["context"], case["candidate"])},
    ]
