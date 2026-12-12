"""Run dictation.run_eval in the public Halo 1.3.0 image on one Modal H100, with no token or secret.

A harness for the judges' path, not part of it. The checkout is DICTATION_CHECKOUT (a copy of
local_dictation at the commit under test). With --source hub the models and the frozen data come
from the public Hub repos into an empty cache; with --source volume the SFT and DPO checkpoints
come from the training volume (a pre-publication check). All runs of a plan share one container:

  DICTATION_CHECKOUT=<dir> modal run dictation/image_check.py --out-dir <dir> --seeds 1,2,3

With --retrain it runs dictation.retrain_local (SFT then DPO from the Hub data) and scores the retrained model.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN")
VOLUME_MODELS = {"sft": "/mnt/halo/checkpoints/sft/checkpoint-754", "dpo": "/mnt/halo/checkpoints/dpo/checkpoint-76"}

app = modal.App("dictation-image-check")
volume = modal.Volume.from_name("dictation-runs")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    # Modal's in-container client needs these; torch and transformers stay as shipped.
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .add_local_dir(os.environ.get("DICTATION_CHECKOUT", "."), "/workspace")
)


def _plan(source: str, seeds: list[int], sets: list[str], models: list[str], limit: int) -> list[tuple[str, list[str]]]:
    runs = []
    for seed in seeds:
        for name in sets:
            for model in models:
                target = VOLUME_MODELS[model] if source == "volume" and model in VOLUME_MODELS else model
                cmd = ["python", "-m", "dictation.run_eval", "--set", name, "--model", target,
                       "--seed", str(seed), "--out", f"/tmp/out/{model}-{name}-s{seed}.jsonl"]
                if limit:
                    cmd += ["--limit", str(limit)]
                runs.append((f"{model}-{name}-s{seed}", cmd))
    return runs


@app.function(gpu="H100", image=image, volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def run_commands(runs: list[tuple[str, list[str]]]) -> dict[str, str]:
    """Run each command in /workspace with a fresh HF cache; return prediction files and logs."""
    env = {k: v for k, v in os.environ.items() if k not in TOKEN_VARS}
    env.update({"HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})
    probe = subprocess.run(
        ["python", "-c", "import torch, transformers, huggingface_hub; print(torch.__version__, "
         "transformers.__version__, huggingface_hub.__version__, torch.cuda.get_device_name())"],
        capture_output=True, text=True, env=env, cwd="/workspace", check=True,
    )
    files = {"environment.txt": f"torch transformers huggingface_hub gpu: {probe.stdout.strip()}\n"
                                f"token vars set: {[k for k in TOKEN_VARS if k in env]}\n"
                                f"hf token file: {Path.home().joinpath('.cache/huggingface/token').exists()}\n"
                                f"local data folder: {Path('/workspace/data').exists()}\n"}
    sys.stdout.write(files["environment.txt"])
    for name, cmd in runs:
        sys.stdout.write(f"$ {' '.join(cmd)}\n")
        done = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd="/workspace")
        files[f"log-{name}.txt"] = f"$ {' '.join(cmd)}\nexit {done.returncode}\n{done.stdout}\n{done.stderr[-4000:]}"
        sys.stdout.write(f"{done.stdout or done.stderr[-4000:]}\n")
        sys.stdout.flush()
        out = Path(f"/tmp/out/{name}.jsonl")
        if out.exists():
            files[out.name] = out.read_text(encoding="utf-8")
    return files


def _retrain_plan(seeds: list[int], sets: list[str], smoke: bool) -> list[tuple[str, list[str]]]:
    """dictation.retrain_local from the Hub data, then run_eval on the retrained SFT and DPO models."""
    cmd = ["python", "-m", "dictation.retrain_local", "--work", "/tmp/retrain"] + (["--smoke"] if smoke else [])
    runs = [("retrain", cmd)]
    for seed in seeds:
        for name in sets:
            for model in ("sft", "dpo"):
                runs.append((f"{model}-retrained-{name}-s{seed}", [
                    "python", "-m", "dictation.run_eval", "--set", name, "--model", f"/tmp/retrain/{model}-final",
                    "--seed", str(seed), "--out", f"/tmp/out/{model}-retrained-{name}-s{seed}.jsonl"]))
    return runs


@app.local_entrypoint()
def main(out_dir: str, source: str = "hub", seeds: str = "1,2,3", sets: str = "test2,test",
         models: str = "base,sft,dpo", limit: int = 0, retrain: bool = False, smoke: bool = False) -> None:
    seed_list, set_list = [int(s) for s in seeds.split(",")], sets.split(",")
    plan = (_retrain_plan(seed_list, set_list, smoke) if retrain
            else _plan(source, seed_list, set_list, models.split(","), limit))
    files = run_commands.remote(plan)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (target / name).write_text(text, encoding="utf-8")
    sys.stdout.write(f"wrote {len(files)} files to {target}\n")
