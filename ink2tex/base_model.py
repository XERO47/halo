"""The base model Ink2TeX trains, pinned, and how its chat turns end. Imports nothing heavy, so the Modal launcher
reads it too."""

BASE_MODEL = "nvidia/Nemotron-Mini-4B-Instruct"
BASE_REVISION = "791833e92ebddb0bc2c1007f6d2b6764f886a2ae"
ASSISTANT_PREFIX = "<extra_id_1>Assistant\n"
# The template closes no assistant turn: the next turn's <extra_id_1> does. Training takes it as the turn terminator,
# so Halo closes each answer with it, and generation stops there or at the tokenizer's own </s>.
TURN_END = "<extra_id_1>"
STOP_TOKENS = ("</s>", TURN_END)
