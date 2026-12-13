"""Greedy batched transcription with Nemotron-Mini-4B-Instruct, base or with an Ink2TeX adapter. Needs torch,
transformers and peft (the Halo image has them)."""

from __future__ import annotations

import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from ink2tex.base_model import STOP_TOKENS

MAX_NEW_TOKENS = 32


def load_model(base: str, adapter: str | None = None, *, revision: str | None = None):
    """``base`` in bf16 on the GPU, with ``adapter`` merged in when given."""
    model = AutoModelForCausalLM.from_pretrained(
        base, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.cuda().eval()


def load_tokenizer(base: str, *, revision: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def transcribe(model, tokenizer, items: list[dict], *, batch: int = 32) -> dict[str, str]:
    """Greedy completions for ``items`` (id plus messages ending on the user turn), id -> raw text without special
    tokens. Rows are batched by length; greedy decoding makes the result independent of any seed."""
    stop_ids = [tokenizer.convert_tokens_to_ids(t) for t in STOP_TOKENS]
    ordered = sorted(items, key=lambda i: len(json.dumps(i["messages"])))
    out = {}
    for offset in range(0, len(ordered), batch):
        chunk = ordered[offset : offset + batch]
        texts = [
            tokenizer.apply_chat_template(i["messages"], add_generation_prompt=True, tokenize=False) for i in chunk
        ]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        decoded = tokenizer.batch_decode(generated[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        out.update({item["id"]: text for item, text in zip(chunk, decoded, strict=True)})
    return out
