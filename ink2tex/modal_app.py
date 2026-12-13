"""Halo LoRA SFT of Nemotron-Mini-4B-Instruct on Ink2TeX, and greedy batched transcription, on Modal.

Each stage runs in one H100 container and exits when it returns:

  python -m modal run ink2tex/modal_app.py::stage_a --data <unpacked ink2tex-data>    # masking, baselines, smoke
  python -m modal run ink2tex/modal_app.py::stage_c --data <dir>                      # the SFT run, val per epoch
  python -m modal run ink2tex/modal_app.py::final_test --data <dir> --checkpoint <n>  # sealed test, once

Only train.jsonl is uploaded for training. Evaluation prompts carry the system and user turns and an opaque id;
gold answers and metadata never leave the local side. Outputs land in ink2tex/runs/<stage>/. Imports sit inside
functions on purpose: torch, peft and whitehalo exist only in the image, which also carries the ink2tex package.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from pathlib import Path

import modal

from ink2tex.base_model import ASSISTANT_PREFIX, BASE_MODEL, BASE_REVISION, STOP_TOKENS, TURN_END

app = modal.App("ink2tex-halo")
volume = modal.Volume.from_name("ink2tex-runs", create_if_missing=True, version=2)

# Same image definition as the dictation runs, so Modal reuses the cached layers.
halo_base = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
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
halo_image = halo_base.add_local_python_source("ink2tex")

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]
SFT_SETTINGS = {
    "lora_r": 64,
    "lora_alpha": 128,
    "lora_dropout": 0.05,
    "learning_rate": 1.0e-4,
    "num_train_epochs": 3,
    "per_device_train_batch_size": 16,
    "gradient_accumulation_steps": 2,
    "warmup_ratio": 0.03,
    "lr_scheduler_type": "cosine",
    "seed": 42,
    "bf16": True,
    "max_length": 1024,
}
ROOT = Path("/mnt/halo")
DATA = ROOT / "ink2tex" / "data"


def _prepare_scratch() -> None:
    import tempfile  # noqa: PLC0415

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "ink2tex/data", "ink2tex/outputs"):
        (ROOT / subdir).mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(ROOT / "tmp")
    tempfile.tempdir = str(ROOT / "tmp")
    os.chdir("/workspace")


def _base_dir() -> str:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return snapshot_download(
        BASE_MODEL,
        revision=BASE_REVISION,
        allow_patterns=["config.json", "pytorch_model.bin", "tokenizer*", "special_tokens_map.json"],
    )


def _write_rows(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def _generate(base: str, adapter: str | None, items: list[dict], *, batch: int = 32) -> dict[str, str]:
    import torch  # noqa: PLC0415

    from ink2tex.transcribe import load_model, load_tokenizer, transcribe  # noqa: PLC0415

    model = load_model(base, adapter)
    predictions = transcribe(model, load_tokenizer(base), items, batch=batch)
    del model
    torch.cuda.empty_cache()
    return predictions


def _check_masking(base: str, rows: list[dict]) -> dict:
    """Bake ``rows`` with Halo's own prepare_dataset.py and report which tokens carry a training label."""
    from datasets import load_from_disk  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    script = "/workspace/scripts/before_training/prepare_dataset.py"
    source = _write_rows(ROOT / "ink2tex" / "mask_check" / "rows.jsonl", rows)
    output = ROOT / "ink2tex" / "mask_check" / f"baked-{int(time.time())}"
    proc = subprocess.run(
        [
            "python",
            script,
            "--model_name_or_path",
            base,
            "--input",
            source,
            "--output",
            str(output),
            "--conversation_field",
            "messages",
            "--assistant_message_template",
            ASSISTANT_PREFIX,
            "--eos_token",
            TURN_END,
            "--max_length",
            str(SFT_SETTINGS["max_length"]),
            "--num_proc",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    report = {"returncode": proc.returncode, "log_tail": (proc.stdout + proc.stderr)[-3000:]}
    if proc.returncode != 0:
        return report
    tokenizer = AutoTokenizer.from_pretrained(base)
    baked = load_from_disk(str(output))
    split = baked[next(iter(baked))] if hasattr(baked, "keys") else baked
    report["columns"] = split.column_names
    report["rows"] = []
    for row in split.select(range(min(len(split), len(rows)))):
        ids = row["input_ids"]
        if "labels" in row:
            trained = [t for t, label in zip(ids, row["labels"], strict=True) if label != -100]
        else:
            trained = [t for t, keep in zip(ids, row["completion_mask"], strict=True) if keep]
        report["rows"].append(
            {
                "tokens": len(ids),
                "tail": tokenizer.decode(ids[-12:]),
                "trained_text": tokenizer.decode(trained),
                "trained_tokens": tokenizer.convert_ids_to_tokens(trained),
            }
        )
    return report


def _predictions(stage: str, name: str, base: str, adapter: str | None, items: list[dict], **kwargs) -> dict:
    """``_generate`` once per stage and name: kept on the volume, and reused when the same ids were asked before."""
    path = ROOT / "ink2tex" / "outputs" / stage / f"{name}.json"
    if path.exists():
        kept = json.loads(path.read_text(encoding="utf-8"))
        if set(kept) == {i["id"] for i in items}:
            return kept
    predictions = _generate(base, adapter, items, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(predictions, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return predictions


def _final_model_dir(output_dir: Path) -> Path:
    checkpoints = sorted(
        (p for p in output_dir.glob("checkpoint-*") if (p / "adapter_config.json").exists()),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if not checkpoints:
        raise FileNotFoundError(
            f"no adapter checkpoint under {output_dir}: {sorted(p.name for p in output_dir.iterdir())}"
        )
    return checkpoints[-1]


def _sft(name: str, base: str, *, rows_file: str, total_rows: int, max_steps: int = 0) -> dict:
    """Halo LoRA SFT. A full run saves an adapter per epoch; a smoke run saves its last step only."""
    import whitehalo as wh  # noqa: PLC0415

    s = SFT_SETTINGS
    global_batch = s["per_device_train_batch_size"] * s["gradient_accumulation_steps"]
    steps = max_steps or math.ceil(total_rows / global_batch) * s["num_train_epochs"]
    output_dir = ROOT / "checkpoints" / name
    extras = {
        "conversation_field": "messages",
        "assistant_message_template": ASSISTANT_PREFIX,
        "eos_token": TURN_END,
        "use_peft": True,
        "lora_r": s["lora_r"],
        "lora_alpha": s["lora_alpha"],
        "lora_dropout": s["lora_dropout"],
        "lora_target_modules": LORA_TARGETS,
        "per_device_train_batch_size": s["per_device_train_batch_size"],
        "gradient_accumulation_steps": s["gradient_accumulation_steps"],
        "learning_rate": s["learning_rate"],
        "lr_scheduler_type": s["lr_scheduler_type"],
        # warmup_ratio as steps: the same ceil(ratio * total) the Trainer would take.
        "warmup_steps": math.ceil(s["warmup_ratio"] * steps),
        "max_length": s["max_length"],
        "packing": False,
        "bf16": s["bf16"],
        "seed": s["seed"],
        "eval_strategy": "no",
        "save_only_model": True,
        "logging_steps": 5,
        "report_to": "none",
    }
    if max_steps:
        # Halo saves nothing after train(); step saving with a huge interval saves the last step only.
        extras.update(max_steps=max_steps, save_strategy="steps", save_steps=1_000_000, save_total_limit=1)
    else:
        extras.update(
            num_train_epochs=s["num_train_epochs"], save_strategy="epoch", save_total_limit=s["num_train_epochs"]
        )
    start = time.time()
    result = wh.sft(
        wh.InlineConfig(
            model_name_or_path=base,
            output_dir=output_dir,
            dataset=(rows_file,),
            extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in extras.items()),
        )
    )
    if result.returncode != 0:
        raise RuntimeError(f"SFT {name} exited with {result.returncode}")
    last = _final_model_dir(output_dir)
    volume.commit()
    state = json.loads((last / "trainer_state.json").read_text()) if (last / "trainer_state.json").exists() else {}
    checkpoints = sorted((str(p) for p in output_dir.glob("checkpoint-*")), key=lambda p: int(p.split("-")[-1]))
    return {
        "output_dir": str(output_dir),
        "checkpoints": checkpoints,
        "seconds": round(time.time() - start, 1),
        "config": {
            **extras,
            "model_name_or_path": f"{BASE_MODEL}@{BASE_REVISION}",
            "dataset": [rows_file],
            "planned_steps": steps,
        },
        "log_history": state.get("log_history", []),
    }


@app.function(image=halo_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def run_stage_a(payload: bytes) -> dict:
    """Masking check, base-model baselines on validation, and a short LoRA smoke run with its predictions."""
    job = json.loads(payload)
    _prepare_scratch()
    base = _base_dir()
    meta = {"base_model": BASE_MODEL, "base_revision": BASE_REVISION, "stop_tokens": list(STOP_TOKENS)}
    meta["masking"] = _check_masking(base, job["mask_rows"])
    os.write(1, (json.dumps(meta["masking"], indent=1)[:6000] + "\n").encode())
    outputs = {}
    for name, items in job["eval_sets"].items():
        start = time.time()
        batch = 16 if "fewshot" in name else 32
        outputs[f"base.{name}"] = _predictions("stage-a", f"base.{name}", base, None, items, batch=batch)
        meta[f"base.{name}.seconds"] = round(time.time() - start, 1)
    rows_file = str(DATA / "train.jsonl")
    if not Path(rows_file).exists():
        raise FileNotFoundError("train.jsonl is not on the volume: run the local entrypoint, which uploads it")
    try:
        meta["smoke"] = _sft("smoke", base, rows_file=rows_file, total_rows=job["train_rows"], max_steps=10)
    except RuntimeError as error:
        # Return the baselines anyway; the local side reports the failure and exits non-zero.
        meta["error"] = str(error)
        return {"meta": meta, "outputs": outputs}
    outputs["smoke.validation_head"] = _generate(base, meta["smoke"]["checkpoints"][-1], job["smoke_items"])
    volume.commit()
    return {"meta": meta, "outputs": outputs}


@app.function(image=halo_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def run_stage_c(payload: bytes) -> dict:
    """The SFT run, then greedy validation predictions from every epoch's adapter."""
    job = json.loads(payload)
    _prepare_scratch()
    base = _base_dir()
    meta = {"sft": _sft(job["name"], base, rows_file=str(DATA / "train.jsonl"), total_rows=job["train_rows"])}
    outputs = {}
    for checkpoint in meta["sft"]["checkpoints"]:
        name = f"{Path(checkpoint).name}.validation"
        outputs[name] = _predictions(f"stage-c-{job['name']}", name, base, checkpoint, job["validation"])
    volume.commit()
    return {"meta": meta, "outputs": outputs}


@app.function(image=halo_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def run_final_test(payload: bytes) -> dict:
    """Test predictions from the base model (both prompts) and the selected adapter, then its merged export."""
    import torch  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    job = json.loads(payload)
    _prepare_scratch()
    base = _base_dir()
    if not Path(job["checkpoint"], "adapter_config.json").exists():
        raise FileNotFoundError(f"no adapter at {job['checkpoint']}")
    outputs = {
        "base.test_zeroshot": _predictions("final-test", "base.test_zeroshot", base, None, job["test_zeroshot"]),
        "base.test_fewshot": _predictions(
            "final-test", "base.test_fewshot", base, None, job["test_fewshot"], batch=16
        ),
        "sft.test": _predictions("final-test", "sft.test", base, job["checkpoint"], job["test_zeroshot"]),
    }
    merged = ROOT / "ink2tex" / "merged" / Path(job["checkpoint"]).name
    from ink2tex.transcribe import load_model  # noqa: PLC0415

    model = load_model(base, job["checkpoint"]).to(torch.bfloat16)
    model.save_pretrained(merged, safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(merged)
    volume.commit()
    return {"meta": {"checkpoint": job["checkpoint"], "merged_dir": str(merged)}, "outputs": outputs}


def _upload_train(data_dir: str) -> str:
    from ink2tex.pilot_data import file_sha256  # noqa: PLC0415

    source = Path(data_dir) / "pilot" / "train.jsonl"
    with volume.batch_upload(force=True) as upload:
        upload.put_file(str(source), "/ink2tex/data/train.jsonl")
    return file_sha256(source)


def _save(stage: str, result: dict, extra_meta: dict) -> None:
    directory = Path("ink2tex/runs") / stage
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "meta.json").write_text(json.dumps({**extra_meta, **result["meta"]}, indent=2), encoding="utf-8")
    for name, predictions in result["outputs"].items():
        (directory / f"{name}.json").write_text(
            json.dumps(predictions, indent=1, ensure_ascii=False), encoding="utf-8"
        )
    sys_out = f"wrote {len(result['outputs'])} prediction files to {directory}\n"
    os.write(1, sys_out.encode())


@app.local_entrypoint()
def stage_a(data: str) -> None:
    from ink2tex.pilot_data import few_shot_items, prompt_items, read_split  # noqa: PLC0415

    train, train_meta = read_split(data, "train")
    validation, _ = read_split(data, "validation")
    items = prompt_items(validation)
    payload = {
        "mask_rows": [{"messages": r["messages"]} for r in train[:6]],
        "train_rows": len(train),
        "eval_sets": {"validation_zeroshot": items, "validation_fewshot": few_shot_items(items, train, train_meta)},
        "smoke_items": items[:48],
    }
    sha = _upload_train(data)
    _save("stage-a", run_stage_a.remote(json.dumps(payload).encode()), {"train_sha256": sha})


@app.local_entrypoint()
def stage_c(data: str, name: str = "sft-r64") -> None:
    from ink2tex.pilot_data import prompt_items, read_split  # noqa: PLC0415

    train, _ = read_split(data, "train")
    validation, _ = read_split(data, "validation")
    payload = {"name": name, "train_rows": len(train), "validation": prompt_items(validation)}
    sha = _upload_train(data)
    _save(f"stage-c-{name}", run_stage_c.remote(json.dumps(payload).encode()), {"train_sha256": sha})


@app.local_entrypoint()
def final_test(data: str, checkpoint: str) -> None:
    """Run only after the model, prompt, decoding and scorer are frozen (ink2tex/runs/freeze.json)."""
    from ink2tex.pilot_data import few_shot_items, prompt_items, read_split  # noqa: PLC0415

    if not Path("ink2tex/runs/freeze.json").exists():
        raise SystemExit("ink2tex/runs/freeze.json is missing: freeze the selection before opening the test split")
    train, train_meta = read_split(data, "train")
    test, _ = read_split(data, "test")
    items = prompt_items(test)
    payload = {
        "checkpoint": checkpoint,
        "test_zeroshot": items,
        "test_fewshot": few_shot_items(items, train, train_meta),
    }
    _save("final-test", run_final_test.remote(json.dumps(payload).encode()), {})


@app.function(image=halo_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def run_eval_command(adapter: str, seeds: list[int]) -> dict:
    """The manifest's eval command, as written, on the base model and on ``adapter``, reading the data from the
    volume."""
    _prepare_scratch()
    base = _base_dir()
    reports = {}
    runs = [
        (f"{name}-s{seed}", [*extra, "--seed", str(seed)])
        for seed in seeds
        for name, extra in (("base", []), ("finetuned", ["--adapter", adapter]))
    ]
    for name, extra in runs:
        out = ROOT / "ink2tex" / "eval-command" / name
        command = [
            "python",
            "-m",
            "ink2tex.evaluate",
            "--split",
            "test",
            "--data",
            str(DATA),
            "--model",
            base,
            "--out",
            str(out),
            *extra,
        ]
        start = time.time()
        subprocess.run(command, check=True, cwd="/root", env={**os.environ, "PYTHONPATH": "/root:/workspace"})
        reports[name] = json.loads((out / "report.json").read_text())
        reports[name]["seconds"] = round(time.time() - start, 1)
    return reports


@app.local_entrypoint()
def eval_check(data: str, adapter: str, seeds: str = "1,2,3") -> None:
    with volume.batch_upload(force=True) as upload:
        for split in ("train", "validation", "test"):
            for suffix in ("jsonl", "meta.jsonl"):
                upload.put_file(
                    str(Path(data) / "pilot" / f"{split}.{suffix}"), f"/ink2tex/data/pilot/{split}.{suffix}"
                )
    reports = run_eval_command.remote(adapter, [int(s) for s in seeds.split(",")])
    directory = Path("ink2tex/runs/eval-command")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "reports.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    os.write(1, json.dumps({k: v["overall"] for k, v in reports.items()}, indent=2).encode() + b"\n")
