"""Halo training and batched generation for the dictation cleanup model on Modal.

Each stage runs in exactly one GPU container and exits when it returns:

  python -m modal run modal_app.py::stage1 --smoke      # 10 SFT steps, tiny generations
  python -m modal run modal_app.py::stage1              # SFT, dev predictions, GRPO samples
  python -m modal run modal_app.py::stage2 [--smoke]    # offline GRPO and matched extra SFT
  python -m modal run modal_app.py::final_test          # frozen test predictions, once

The local entrypoints build the inputs with dictation.experiments and write every
output under runs/modal/<stage>/. Checkpoints stay on the dictation-runs volume.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

app = modal.App("dictation-halo")
volume = modal.Volume.from_name("dictation-runs", create_if_missing=True, version=2)

# Same definition as the guardrail runs, so Modal reuses the cached image.
halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ROOT = Path("/mnt/halo")
GREEDY = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None, "repetition_penalty": 1.0}


def _prepare_scratch() -> None:
    import tempfile

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "data", "outputs"):
        (ROOT / subdir).mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(ROOT / "tmp")
    tempfile.tempdir = str(ROOT / "tmp")
    os.chdir("/workspace")


def _write_rows(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def _final_model_dir(output_dir: Path) -> Path:
    """The run's saved model: output_dir itself, or its last checkpoint."""
    if (output_dir / "config.json").exists():
        return output_dir
    checkpoints = sorted(
        (p for p in output_dir.glob("checkpoint-*") if (p / "config.json").exists()),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if not checkpoints:
        raise FileNotFoundError(f"no saved model under {output_dir}: {sorted(p.name for p in output_dir.iterdir())}")
    return checkpoints[-1]


def _ensure_tokenizer(model_dir: Path) -> None:
    from transformers import AutoTokenizer

    if not (model_dir / "tokenizer_config.json").exists():
        AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(model_dir)


def _model_revision() -> str:
    from huggingface_hub import model_info

    return model_info(BASE_MODEL).sha


def _sft(name: str, data_rows: list[dict], init: str, *, epochs: float, lr: float,
         per_device: int, accum: int, max_steps: int = 0) -> dict:
    import whitehalo as wh

    data_path = _write_rows(ROOT / "data" / f"{name}.jsonl", data_rows)
    output_dir = ROOT / "checkpoints" / name
    extras = [
        wh.ConfigEntry(key="conversation_field", value="prompt"),
        wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
        wh.ConfigEntry(key="use_peft", value=False),
        wh.ConfigEntry(key="per_device_train_batch_size", value=per_device),
        wh.ConfigEntry(key="gradient_accumulation_steps", value=accum),
        wh.ConfigEntry(key="learning_rate", value=lr),
        wh.ConfigEntry(key="max_length", value=512),
        wh.ConfigEntry(key="packing", value=False),
        wh.ConfigEntry(key="eval_strategy", value="no"),
        wh.ConfigEntry(key="seed", value=42),
        # Halo saves nothing after train(); step saving with a huge interval saves the last step only.
        wh.ConfigEntry(key="save_strategy", value="steps"),
        wh.ConfigEntry(key="save_steps", value=1_000_000),
        wh.ConfigEntry(key="save_total_limit", value=1),
        wh.ConfigEntry(key="save_only_model", value=True),
        wh.ConfigEntry(key="logging_steps", value=10),
        wh.ConfigEntry(key="report_to", value="none"),
    ]
    extras.append(wh.ConfigEntry(key="max_steps", value=max_steps) if max_steps
                  else wh.ConfigEntry(key="num_train_epochs", value=epochs))
    start = time.time()
    result = wh.sft(wh.InlineConfig(
        model_name_or_path=init, output_dir=output_dir, dataset=(data_path,), extra=tuple(extras),
    ))
    if result.returncode != 0:
        raise RuntimeError(f"SFT {name} exited with {result.returncode}")
    model_dir = _final_model_dir(output_dir)
    _ensure_tokenizer(model_dir)
    volume.commit()
    return {"model_dir": str(model_dir), "seconds": round(time.time() - start, 1), "rows": len(data_rows),
            "epochs": epochs, "max_steps": max_steps, "lr": lr, "global_batch": per_device * accum}


def _grpo(name: str, groups: list[dict], init: str, *, lr: float, accum: int) -> dict:
    import whitehalo as wh

    data_path = _write_rows(ROOT / "data" / f"{name}.jsonl", groups)
    output_dir = ROOT / "checkpoints" / name
    extras = [
        wh.ConfigEntry(key="use_peft", value=False),
        wh.ConfigEntry(key="loss_type", value="dapo"),
        wh.ConfigEntry(key="kl_beta", value=0.0),
        wh.ConfigEntry(key="per_device_train_batch_size", value=1),
        wh.ConfigEntry(key="gradient_accumulation_steps", value=accum),
        wh.ConfigEntry(key="num_train_epochs", value=1.0),
        wh.ConfigEntry(key="learning_rate", value=lr),
        wh.ConfigEntry(key="max_prompt_length", value=384),
        wh.ConfigEntry(key="max_completion_length", value=192),
        wh.ConfigEntry(key="eval_strategy", value="no"),
        wh.ConfigEntry(key="seed", value=42),
        # Halo saves nothing after train(); step saving with a huge interval saves the last step only.
        wh.ConfigEntry(key="save_strategy", value="steps"),
        wh.ConfigEntry(key="save_steps", value=1_000_000),
        wh.ConfigEntry(key="save_total_limit", value=1),
        wh.ConfigEntry(key="save_only_model", value=True),
        wh.ConfigEntry(key="logging_steps", value=5),
        wh.ConfigEntry(key="report_to", value="none"),
        wh.ConfigEntry(key="dataloader_drop_last", value=False),
        wh.ConfigEntry(key="remove_unused_columns", value=False),
    ]
    start = time.time()
    result = wh.grpo(
        wh.InlineConfig(model_name_or_path=init, output_dir=output_dir, dataset=(data_path,), extra=tuple(extras)),
        mode=wh.GrpoMode.OFFLINE,
    )
    if result.returncode != 0:
        raise RuntimeError(f"offline GRPO {name} exited with {result.returncode}")
    model_dir = _final_model_dir(output_dir)
    _ensure_tokenizer(model_dir)
    volume.commit()
    return {"model_dir": str(model_dir), "seconds": round(time.time() - start, 1), "groups": len(groups),
            "lr": lr, "global_batch_completions": accum,
            "completions": sum(len(g["completions"]) for g in groups)}


def _dpo(name: str, pairs: list[dict], init: str, *, lr: float, beta: float, epochs: float, batch: int) -> dict:
    """Halo DPO; the frozen reference is a copy of init (full fine-tune)."""
    import whitehalo as wh

    data_path = _write_rows(ROOT / "data" / f"{name}.jsonl", pairs)
    output_dir = ROOT / "checkpoints" / name
    extras = [
        wh.ConfigEntry(key="use_peft", value=False),
        wh.ConfigEntry(key="beta", value=beta),
        wh.ConfigEntry(key="loss_type", value=["sigmoid"]),
        wh.ConfigEntry(key="per_device_train_batch_size", value=batch),
        wh.ConfigEntry(key="gradient_accumulation_steps", value=1),
        wh.ConfigEntry(key="num_train_epochs", value=epochs),
        wh.ConfigEntry(key="learning_rate", value=lr),
        wh.ConfigEntry(key="max_length", value=512),
        wh.ConfigEntry(key="eval_strategy", value="no"),
        wh.ConfigEntry(key="seed", value=42),
        wh.ConfigEntry(key="save_strategy", value="steps"),
        wh.ConfigEntry(key="save_steps", value=1_000_000),
        wh.ConfigEntry(key="save_total_limit", value=1),
        wh.ConfigEntry(key="save_only_model", value=True),
        wh.ConfigEntry(key="logging_steps", value=5),
        wh.ConfigEntry(key="report_to", value="none"),
    ]
    start = time.time()
    result = wh.dpo(wh.InlineConfig(model_name_or_path=init, output_dir=output_dir, dataset=(data_path,),
                                    extra=tuple(extras)))
    if result.returncode != 0:
        raise RuntimeError(f"DPO {name} exited with {result.returncode}")
    model_dir = _final_model_dir(output_dir)
    _ensure_tokenizer(model_dir)
    volume.commit()
    return {"model_dir": str(model_dir), "seconds": round(time.time() - start, 1), "pairs": len(pairs),
            "lr": lr, "beta": beta, "epochs": epochs, "batch": batch}


def _generate(model_dir: str, items: list[dict], *, samples: int = 1, temperature: float = 0.8,
              batch: int = 64, seed: int = 42, max_new_tokens: int = 192) -> list[dict]:
    """Left-padded batched generation; greedy for one sample, pure temperature sampling otherwise."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    sampling = GREEDY if samples == 1 else {
        "do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0,
        "repetition_penalty": 1.0, "num_return_sequences": samples,
    }
    torch.manual_seed(seed)
    rows = []
    for offset in range(0, len(items), batch):
        chunk = items[offset: offset + batch]
        texts = [tokenizer.apply_chat_template(i["messages"], add_generation_prompt=True, tokenize=False) for i in chunk]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            output = model.generate(**encoded, max_new_tokens=max_new_tokens,
                                    pad_token_id=tokenizer.pad_token_id, **sampling)
        decoded = [t.strip() for t in tokenizer.batch_decode(output[:, encoded["input_ids"].shape[1]:], skip_special_tokens=True)]
        for index, item in enumerate(chunk):
            outs = decoded[index * samples:(index + 1) * samples]
            rows.append({"id": item["id"], **({"text": outs[0]} if samples == 1 else {"candidates": outs})})
    del model
    torch.cuda.empty_cache()
    return rows


def _predict_sets(model_dir: str, sets: dict[str, list[dict]], tag: str) -> dict[str, list[dict]]:
    return {f"{tag}.{name}": _generate(model_dir, items) for name, items in sets.items()}


@app.function(image=halo_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def run_stage1(payload: bytes) -> dict:
    """SFT from the base model, then greedy dev predictions and sampled GRPO candidates."""
    job = json.loads(payload)
    _prepare_scratch()
    meta = {"base_model": BASE_MODEL, "base_revision": _model_revision(), "smoke": job["smoke"]}
    outputs = _predict_sets(BASE_MODEL, job["eval_sets"], "base")
    meta["sft"] = _sft(job["sft_name"], job["sft_rows"], BASE_MODEL, epochs=job["sft_epochs"], lr=job["sft_lr"],
                       per_device=16, accum=1, max_steps=10 if job["smoke"] else 0)
    sft_dir = meta["sft"]["model_dir"]
    outputs.update(_predict_sets(sft_dir, job["eval_sets"], "sft"))
    start = time.time()
    outputs["sft.grpo_candidates"] = _generate(sft_dir, job["grpo_items"], samples=8, temperature=0.8, batch=32)
    meta["grpo_sampling"] = {"samples": 8, "temperature": 0.8, "top_p": 1.0, "top_k": 0, "seed": 42,
                             "prompts": len(job["grpo_items"]), "seconds": round(time.time() - start, 1)}
    for name, rows in outputs.items():
        _write_rows(ROOT / "outputs" / job["sft_name"] / f"{name}.jsonl", rows)
    volume.commit()
    return {"meta": meta, "outputs": outputs}


@app.function(image=halo_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def run_stage2(payload: bytes) -> dict:
    """Offline GRPO and step-matched extra SFT, both from the same SFT checkpoint, then dev predictions."""
    job = json.loads(payload)
    _prepare_scratch()
    init = job["sft_dir"]
    meta = {"init": init}
    meta["grpo"] = _grpo(job["grpo_name"], job["groups"], init, lr=job["lr"], accum=job["grpo_accum"])
    # Halo's offline GRPO batches completions, not groups: match extra SFT to the steps GRPO actually took.
    steps = int(Path(meta["grpo"]["model_dir"]).name.split("-")[-1])
    per_device = max(1, round(len(job["extra_rows"]) / steps))
    meta["grpo"]["optimizer_steps"] = steps
    meta["extra_sft"] = _sft(job["extra_name"], job["extra_rows"], init, epochs=1.0, lr=job["lr"],
                             per_device=per_device, accum=1, max_steps=steps)
    outputs = {}
    outputs.update(_predict_sets(meta["grpo"]["model_dir"], job["eval_sets"], "grpo"))
    outputs.update(_predict_sets(meta["extra_sft"]["model_dir"], job["eval_sets"], "extra_sft"))
    for name, rows in outputs.items():
        _write_rows(ROOT / "outputs" / job["grpo_name"] / f"{name}.jsonl", rows)
    volume.commit()
    return {"meta": meta, "outputs": outputs}


@app.function(image=halo_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3600)
def run_final_test(payload: bytes) -> dict:
    """Greedy test predictions for each named model directory."""
    job = json.loads(payload)
    _prepare_scratch()
    outputs = {f"{tag}.test": _generate(model_dir, job["items"]) for tag, model_dir in job["models"].items()}
    return {"meta": {"models": job["models"]}, "outputs": outputs}


@app.function(image=halo_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def run_steps(payload: bytes) -> dict:
    """Run a list of steps in one container. Models are named: "base", any trained name, or a volume path.

    sample:  model, items, samples, temperature, seed, out        -> candidates
    predict: model, sets, tag                                     -> greedy predictions per set
    grpo:    name, init, groups, lr                               -> offline GRPO, batch of 8 completions
    dpo:     name, init, pairs, lr, beta, epochs, batch           -> DPO against a frozen copy of init
    sft:     name, init, rows, lr, match_steps (names), plus_steps -> SFT with the matched step count
    """
    job = json.loads(payload)
    _prepare_scratch()
    models = {"base": BASE_MODEL, **job.get("models", {})}
    steps_taken = {}
    meta, outputs = {"steps": []}, {}
    for step in job["steps"]:
        op = step["op"]
        start = time.time()
        if op == "sample":
            outputs[step["out"]] = _generate(models[step["model"]], step["items"], samples=step["samples"],
                                             temperature=step["temperature"], seed=step["seed"], batch=32)
            info = {"model": step["model"], "prompts": len(step["items"]), "samples": step["samples"],
                    "temperature": step["temperature"], "seed": step["seed"]}
        elif op == "predict":
            outputs.update(_predict_sets(models[step["model"]], step["sets"], step["tag"]))
            info = {"model": step["model"], "sets": {k: len(v) for k, v in step["sets"].items()}}
        elif op == "grpo":
            info = _grpo(step["name"], step["groups"], models[step["init"]], lr=step["lr"], accum=8)
            steps_taken[step["name"]] = int(Path(info["model_dir"]).name.split("-")[-1])
            info["optimizer_steps"] = steps_taken[step["name"]]
            models[step["name"]] = info["model_dir"]
        elif op == "dpo":
            info = _dpo(step["name"], step["pairs"], models[step["init"]], lr=step["lr"], beta=step["beta"],
                        epochs=step["epochs"], batch=step["batch"])
            models[step["name"]] = info["model_dir"]
        elif op == "sft":
            total = step.get("plus_steps", 0) + sum(steps_taken[name] for name in step.get("match_steps", []))
            total = total or step["max_steps"]
            per_device = max(1, round(len(step["rows"]) / total))
            info = _sft(step["name"], step["rows"], models[step["init"]], epochs=1.0, lr=step["lr"],
                        per_device=per_device, accum=1, max_steps=total)
            info["optimizer_steps"] = total
            models[step["name"]] = info["model_dir"]
        else:
            raise ValueError(f"unknown step {op}")
        info.update(op=op, seconds=round(time.time() - start, 1))
        meta["steps"].append(info)
        print(json.dumps(info), flush=True)
    meta["models"] = models
    for name, rows in outputs.items():
        _write_rows(ROOT / "outputs" / job["tag"] / f"{name}.jsonl", rows)
    volume.commit()
    return {"meta": meta, "outputs": outputs}


@app.local_entrypoint()
def steps(job: str) -> None:
    """Run a job file written by dictation.rl (runs/rl/<tag>/job.json) and save into runs/modal/<tag>."""
    payload = Path(job).read_bytes()
    _save(json.loads(payload)["tag"], run_steps.remote(payload))


def _save(stage: str, result: dict) -> None:
    directory = Path("runs/modal") / stage
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "meta.json").write_text(json.dumps(result["meta"], indent=2), encoding="utf-8")
    for name, rows in result["outputs"].items():
        (directory / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps(result["meta"], indent=2))
    print(f"wrote {len(result['outputs'])} prediction files to {directory}")


@app.local_entrypoint()
def stage1(smoke: bool = False, epochs: float = 2.0, lr: float = 2.0e-5) -> None:
    from dictation.experiments import stage1_payload

    payload = stage1_payload(smoke=smoke, epochs=epochs, lr=lr)
    _save("stage1-smoke" if smoke else "stage1", run_stage1.remote(json.dumps(payload).encode()))


@app.local_entrypoint()
def stage2(smoke: bool = False) -> None:
    from dictation.experiments import stage2_payload

    payload = stage2_payload(smoke=smoke)
    _save("stage2-smoke" if smoke else "stage2", run_stage2.remote(json.dumps(payload).encode()))


@app.local_entrypoint()
def final_test() -> None:
    from dictation.experiments import final_test_payload

    _save("final-test", run_final_test.remote(json.dumps(final_test_payload()).encode()))
