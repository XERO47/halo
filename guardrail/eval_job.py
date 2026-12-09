"""One-container eval job: boot vLLM, wait for health, evaluate, save, exit.

Runs as a single Modal function, so exactly one GPU container exists while it
runs and it terminates when the function returns. Results go to the volume and
are echoed to the Modal log. Locally: `modal run guardrail/eval_job.py`.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

app = modal.App("guardrail-eval-one")

volume = modal.Volume.from_name("guardrail-runs", create_if_missing=True, version=2)

vllm_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12"
    )
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "PYTHONPATH": "/root/guardrail_pkg"})
    .add_local_dir(
        Path(__file__).parent.parent.as_posix(),
        remote_path="/root/guardrail_pkg",
    )
)

CASES_PATH = Path(__file__).parent / "_cases_payload.json"


def _boot_vllm(adapter: bool) -> subprocess.Popen:
    args = [
        "vllm", "serve", "Qwen/Qwen3-4B-Instruct-2507",
        "--host", "0.0.0.0", "--port", "8000", "--max-model-len", "4096",
    ]
    if adapter:
        args += ["--enable-lora", "--lora-modules",
                 "tuned=/mnt/halo/checkpoints/guardrail-lora-smoke/checkpoint-20"]
    return subprocess.Popen(args)


def _wait_health(minutes: float = 12.0) -> None:
    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError("vLLM never became healthy")


@app.function(
    gpu="H100",
    image=vllm_image,
    volumes={"/mnt/halo": volume},
    timeout=3 * 3600,
)
def evaluate(adapter: bool, split: str, limit: int, seed: int = 0) -> str:
    """Serve, evaluate the requested cases, write predictions to the volume."""
    from guardrail.prompts import build_eval_messages
    from guardrail.score import score_prediction, aggregate

    cases = [json.loads(line) for line in CASES_PATH.read_text(encoding="utf-8").splitlines()]
    cases = [c for c in cases if c["split"] == split][:limit] if limit else [
        c for c in cases if c["split"] == split]

    proc = _boot_vllm(adapter)
    try:
        _wait_health()
        model_name = "tuned" if adapter else "Qwen/Qwen3-4B-Instruct-2507"
        results = []
        for i, case in enumerate(cases):
            body = json.dumps({
                "model": model_name,
                "messages": build_eval_messages(case),
                "temperature": 0.0, "max_tokens": 96, "seed": seed,
            }).encode()
            req = urllib.request.Request(
                "http://localhost:8000/v1/chat/completions",
                data=body, headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = json.loads(resp.read())["choices"][0]["message"]["content"] or ""
            results.append({
                "case_id": case["case_id"], "pair_id": case["pair_id"],
                "family": case["family"], "family_group": case.get("family_group", "trained"),
                "template_slot": case.get("template_slot", 0), "language": case["language"],
                **score_prediction(case["gold_verdict"], raw), "raw": raw,
            })
            if (i + 1) % 20 == 0:
                print(f"[{i + 1}/{len(cases)}]", flush=True)
    finally:
        proc.terminate()

    tag = f"{'tuned' if adapter else 'base'}-{split}"
    out = Path("/mnt/halo/evals") / f"preds-{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in results:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    volume.commit()
    report = aggregate(results, "language")
    summary = json.dumps({"out": str(out), "n": len(results), "by_language": report}, ensure_ascii=False, indent=1)
    print(summary, flush=True)
    return summary


@app.local_entrypoint()
def main(adapter: bool = False, split: str = "val", limit: int = 60) -> None:
    print(evaluate.remote(adapter=adapter, split=split, limit=limit))
