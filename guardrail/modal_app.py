"""Modal app for the guardrail project, on Halo's official images.

Three functions, run separately (human-docs/modal.md is the reference this follows):

  python -m modal deploy guardrail/modal_app.py     # one deploy, then:
  python -m modal run guardrail/modal_app.py::upload_dataset   # train.jsonl -> volume
  python -m modal run guardrail/modal_app.py::sft_halo --max-steps 20   # smoke
  python -m modal run guardrail/modal_app.py::sft_halo                  # full
  # serve + evaluate:
  python -m modal deploy guardrail/modal_app.py; python -m guardrail.evaluate_endpoint ...

Images: training runs Halo 1.3.0 (hopper) driven by whitehalo; inference runs
Halo's vLLM image. The eval prompt is guardrail.prompts; only serving happens
outside Halo, which the competition rules do not constrain.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

app = modal.App("guardrail-halo")

volume = modal.Volume.from_name("guardrail-runs", create_if_missing=True, version=2)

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

vllm_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12"
    )
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0"})
)


slim_image = modal.Image.debian_slim(python_version="3.12")


@app.function(image=slim_image, volumes={"/mnt/halo": volume}, timeout=10 * 60)
def upload_dataset(train_jsonl: bytes, filename: str = "train.jsonl") -> str:
    path = Path("/mnt/halo/data") / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(train_jsonl)
    volume.commit()
    return f"wrote {len(train_jsonl)} bytes to {path}"


def _prepare_scratch() -> None:
    """Create scratch dirs on the volume and point every temp-file user at them.
    Modal can leave the temp dir on a read-only path, where whitehalo cannot
    write its generated config."""
    import tempfile

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        Path("/mnt/halo", subdir).mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = "/mnt/halo/tmp"
    tempfile.tempdir = "/mnt/halo/tmp"


@app.function(
    image=halo_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def sft_halo(max_steps: int = 0, lora_r: int = 64, epochs: float = 1.0,
             train_file: str = "data/train.jsonl", run_name: str = "") -> dict:
    """Halo LoRA SFT on the guardrail dataset, per the official Modal recipe.
    train_file is relative to the volume root; run_name names the output dir."""
    import whitehalo as wh

    _prepare_scratch()
    os.chdir("/workspace")
    data_path = f"/mnt/halo/{train_file}"

    extras = [
        wh.ConfigEntry(key="conversation_field", value="messages"),
        wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
        wh.ConfigEntry(key="use_peft", value=True),
        wh.ConfigEntry(key="lora_r", value=lora_r),
        wh.ConfigEntry(key="lora_alpha", value=2 * lora_r),
        wh.ConfigEntry(key="per_device_train_batch_size", value=4),
        wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
        wh.ConfigEntry(key="max_length", value=4096),
        wh.ConfigEntry(key="packing", value=True),
        wh.ConfigEntry(key="save_strategy", value="steps"),
        wh.ConfigEntry(key="save_steps", value=100),
        wh.ConfigEntry(key="save_only_model", value=True),
        wh.ConfigEntry(key="report_to", value="none"),
    ]
    if max_steps:
        extras.append(wh.ConfigEntry(key="max_steps", value=max_steps))
    else:
        extras.append(wh.ConfigEntry(key="num_train_epochs", value=epochs))

    tag = run_name or ("smoke" if max_steps else "full")
    cfg = wh.InlineConfig(
        model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        output_dir=Path(f"/mnt/halo/checkpoints/guardrail-lora-{tag}"),
        dataset=(data_path,),
        extra=tuple(extras),
    )
    result = wh.sft(cfg)
    volume.commit()
    checkpoints = sorted(
        p.name for p in Path(f"/mnt/halo/checkpoints/guardrail-lora-{tag}").iterdir()
    )
    return {"returncode": result.returncode, "checkpoint_entries": checkpoints[:10]}


def _serve(adapter_spec: list[str]) -> None:
    args = [
        "vllm", "serve", "Qwen/Qwen3-4B-Instruct-2507",
        "--host", "0.0.0.0", "--port", "8000",
        "--max-model-len", "4096",
    ] + adapter_spec
    process = subprocess.Popen(args)
    # Health check until the engine is up; a failed boot raises instead of hanging.
    deadline = time.time() + 15 * 60
    healthy = False
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited with {process.returncode}")
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5)
            healthy = True
            break
        except Exception:
            time.sleep(5)
    if not healthy:
        process.terminate()
        raise TimeoutError("vLLM did not become healthy in 15 minutes")
    process.wait()


@app.function(
    gpu="H100",
    image=vllm_image,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
    scaledown_window=120,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=8000, startup_timeout=20 * 60)
def serve_base():
    """Serve the untouched base checkpoint."""
    _serve([])


@app.function(
    gpu="H100",
    image=vllm_image,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
    scaledown_window=120,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=8000, startup_timeout=20 * 60)
def serve_tuned():
    """Serve the trained adapter. Adapter output dir is fixed by sft_halo."""
    _serve([
        "--enable-lora",
        "--lora-modules", "tuned=/mnt/halo/checkpoints/guardrail-lora-full",
    ])
