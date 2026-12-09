"""Split and template assignment for guardrail pairs.

Splits are separate index spaces: every family holds its own train, val and
test pair sequences, so growing one never moves a pair of another. Both twins
of a pair, and all language renderings, share the pair's split. Val and test
pairs render from the second structural template, which training never sees; that
makes the trained-family eval a held-out-template slice by construction.
Unseen policy families live only in val and test.
"""

from __future__ import annotations

TRAIN_TEMPLATE_SLOT = 0
EVAL_TEMPLATE_SLOT = 1

SPLIT_ORDER = ("train", "val", "test")


def assign_template_slot(split: str) -> int:
    """Train pairs render from the training template; eval pairs never do."""
    return TRAIN_TEMPLATE_SLOT if split == "train" else EVAL_TEMPLATE_SLOT
