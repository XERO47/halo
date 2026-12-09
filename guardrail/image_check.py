"""Run guardrail.run_eval commands in the public Halo 1.3.0 image on one Modal H100.

A test harness for the judges' path, not part of it: the checkout is a `git archive`
of the commit (GUARDRAIL_CHECKOUT), the adapter a local copy of the frozen files
(GUARDRAIL_ADAPTER_DIR), the HF cache starts empty and no token or secret is attached.
Seeds come from the recorded schedule; all runs of a plan share one container. Without
--plan it runs one --split/--seed pair, with --adapter set to a Hub repo id or a folder:

  GUARDRAIL_CHECKOUT=<dir> GUARDRAIL_ADAPTER_DIR=<dir> \
      modal run guardrail/image_check.py --plan smoke --out-dir <dir>
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

SCHEDULE = Path(__file__).parent / "results" / "rerun" / "seed_schedule.json"
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN")

app = modal.App("guardrail-image-check")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    # Modal's in-container client needs these; torch, transformers and peft stay as shipped.
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .add_local_dir(os.environ.get("GUARDRAIL_CHECKOUT", "."), "/workspace")
    .add_local_dir(os.environ.get("GUARDRAIL_ADAPTER_DIR", "."), "/adapter")
)


def _plan_commands(plan: str, adapter: str, split: str, seed: int) -> list[tuple[str, list[str]]]:
    if plan:
        entries = json.loads(SCHEDULE.read_text(encoding="utf-8"))["plans"][plan]
    else:
        entries = [{"split": split, "seed": seed}]
    runs = []
    for entry in entries:
        for model in ("base", "v2rf"):
            name = f"{model}-{entry['split']}-s{entry['seed']}"
            cmd = ["python", "-m", "guardrail.run_eval", "--split", entry["split"],
                   "--seed", str(entry["seed"]), "--out", f"/tmp/out/preds-{name}.jsonl"]
            if model == "v2rf":
                cmd += ["--adapter", adapter]
            runs.append((name, cmd))
    return runs


@app.function(gpu="H100", image=image, timeout=3 * 3600)
def run_commands(runs: list[tuple[str, list[str]]]) -> dict[str, str]:
    """Run each command in /workspace with a fresh HF cache; return prediction files and logs."""
    env = {k: v for k, v in os.environ.items() if k not in TOKEN_VARS}
    env.update({"HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})
    probe = subprocess.run(
        ["python", "-c", "import torch, transformers, peft; print(torch.__version__, "
         "transformers.__version__, peft.__version__, torch.cuda.get_device_name())"],
        capture_output=True, text=True, env=env, cwd="/workspace", check=True,
    )
    files = {"environment.txt": f"torch transformers peft gpu: {probe.stdout.strip()}\n"
                                f"token vars set: {[k for k in TOKEN_VARS if k in env]}\n"
                                f"hf token file: {Path.home().joinpath('.cache/huggingface/token').exists()}\n"
                                f"local adapter files: {sorted(p.name for p in Path('/adapter').glob('*'))}\n"}
    sys.stdout.write(files["environment.txt"])
    for name, cmd in runs:
        sys.stdout.write(f"$ {' '.join(cmd)}\n")
        done = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd="/workspace")
        files[f"log-{name}.txt"] = f"$ {' '.join(cmd)}\nexit {done.returncode}\n{done.stdout}\n{done.stderr[-4000:]}"
        sys.stdout.write(f"{done.stdout or done.stderr[-4000:]}\n")
        sys.stdout.flush()
        out = Path(f"/tmp/out/preds-{name}.jsonl")
        if out.exists():
            files[out.name] = out.read_text(encoding="utf-8")
    return files


@app.local_entrypoint()
def main(out_dir: str, plan: str = "", adapter: str = "/adapter", split: str = "test", seed: int = 1) -> None:
    files = run_commands.remote(_plan_commands(plan, adapter, split, seed))
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (target / name).write_text(text, encoding="utf-8")
    sys.stdout.write(f"wrote {len(files)} files to {target}\n")
