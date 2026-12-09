"""One-container eval job: boot vLLM, wait for health, evaluate, save, exit.

Exactly one GPU container exists while the function runs, and it terminates
when the function returns. Predictions go to the volume; the summary echoes to
the Modal log. Locally: `modal run guardrail/eval_job.py`.

Code and cases load from the `guardrail-runs` volume (mounted at /mnt/halo: pkg/, cases.jsonl);
the image adds nothing local, so builds stay cache-stable.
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
    .env({"VLLM_SERVER_DEV_MODE": "0"})
)


def _prepare_imports() -> None:
    """Put the package copy on the volume (/mnt/halo/pkg/guardrail) on sys.path."""
    import sys

    if "/mnt/halo/pkg" not in sys.path:
        sys.path.insert(0, "/mnt/halo/pkg")


def _load_cases(split: str, limit: int) -> list[dict]:
    cases = [json.loads(line) for line in Path("/mnt/halo/cases.jsonl").read_text(encoding="utf-8").splitlines()]
    selected = [c for c in cases if c["split"] == split]
    return selected[:limit] if limit else selected


def _boot_vllm(adapter_path: str) -> subprocess.Popen:
    args = [
        "vllm", "serve", "Qwen/Qwen3-4B-Instruct-2507",
        "--host", "0.0.0.0", "--port", "8000", "--max-model-len", "4096",
    ]
    if adapter_path:
        args += ["--enable-lora", "--max-lora-rank", "64",
                 "--lora-modules", f"tuned=/mnt/halo/{adapter_path}"]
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
def evaluate(adapter_path: str, split: str, limit: int, seed: int = 0,
             prompt: str = "verdict_first", max_tokens: int = 96) -> str:
    """Serve, evaluate the requested cases, write predictions to the volume."""
    _prepare_imports()
    from guardrail.prompts import build_eval_messages
    from guardrail.score import aggregate, score_prediction

    cases = _load_cases(split, limit)
    proc = _boot_vllm(adapter_path)
    try:
        _wait_health()
        model_name = "tuned" if adapter_path else "Qwen/Qwen3-4B-Instruct-2507"
        results = []
        for i, case in enumerate(cases):
            body = json.dumps({
                "model": model_name,
                "messages": build_eval_messages(case, prompt),
                "temperature": 0.0, "max_tokens": max_tokens, "seed": seed,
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

    run = Path(adapter_path).parent.name.removeprefix("guardrail-lora-") if adapter_path else "base"
    tag = f"{run}-{split}" if prompt == "verdict_first" else f"{run}-{prompt}-{split}"
    out = Path("/mnt/halo/evals") / f"preds-{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in results:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    volume.commit()
    report = aggregate(results, "language")
    summary = json.dumps(
        {"out": str(out), "n": len(results), "by_language": report},
        ensure_ascii=False, indent=1,
    )
    print(summary, flush=True)
    return summary


@app.local_entrypoint()
def main(adapter_path: str = "", split: str = "val", limit: int = 60,
         prompt: str = "verdict_first", max_tokens: int = 96) -> None:
    """adapter_path is relative to the volume root, e.g. checkpoints/guardrail-lora-full."""
    print(evaluate.remote(adapter_path=adapter_path, split=split, limit=limit,
                          prompt=prompt, max_tokens=max_tokens))
