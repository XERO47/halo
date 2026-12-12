"""Retrain the submitted SFT and DPO models in the Halo image, from the published data, with no Modal account.

The submitted run went through modal_app.py (whitehalo on Modal), which is the record of what ran. This module
repeats its two training stages with `halo launch` on one GPU inside public.ecr.aws/whitecircle/halo:hopper-1.3.0:

  cd local_dictation
  python -m dictation.retrain_local --work /tmp/dictation-retrain
  python -m dictation.run_eval --set test2 --model /tmp/dictation-retrain/dpo-final --seed 1 --out /tmp/eval.jsonl

Inputs come from the public dataset repo: the seed and LLM training cases (SFT rows are built exactly as
dictation.experiments.stage1_payload builds them) and the 300 audited DPO pairs, checked against the sha256 in
results/freeze.json. No judge call and no token are needed. GPU kernels are not bit-deterministic, so a retrain
lands close to, not byte-equal with, the published weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download, snapshot_download

from .corpus import index, read_jsonl
from .experiments import sft_rows

HERE = Path(__file__).resolve().parent.parent
DATA_REPO = "hemlo231/halo-dictation-cleanup-data"
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
BASE_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
FILES = ("data/seed.jsonl", "data/llm/sft_train.jsonl", "training/dpo_pairs.jsonl")


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _fetch(name: str) -> Path:
    local = HERE / name
    if local.exists():
        return local
    return Path(hf_hub_download(DATA_REPO, name, repo_type="dataset"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")


def _config(template: str, work: Path, model: str, output: Path, data: Path, max_steps: int) -> Path:
    config = yaml.safe_load((HERE / "configs" / template).read_text(encoding="utf-8"))
    config.update(model_name_or_path=model, output_dir=str(output), dataset=[str(data)])
    if max_steps:
        config["max_steps"] = max_steps
    path = work / "configs" / template
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _final(output: Path) -> Path:
    if (output / "config.json").exists():
        return output
    checkpoints = sorted(
        (p for p in output.glob("checkpoint-*") if (p / "config.json").exists()),
        key=lambda p: int(p.name.rsplit("-", 1)[1]),
    )
    if not checkpoints:
        raise FileNotFoundError(f"no saved model under {output}")
    return checkpoints[-1]


def _launch(method: str, config: Path, link: Path) -> Path:
    _say(f"$ halo launch {method} {config} -n 1")
    subprocess.run(["halo", "launch", method, str(config), "-n", "1"], check=True)
    output = Path(yaml.safe_load(config.read_text(encoding="utf-8"))["output_dir"])
    final = _final(output)
    if not (final / "tokenizer_config.json").exists():
        from transformers import AutoTokenizer  # noqa: PLC0415  (only inside the image)

        AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION).save_pretrained(final)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(final, target_is_directory=True)
    _say(f"{method}: {final} -> {link}")
    return link


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work", type=Path, required=True, help="scratch directory for data, configs and checkpoints")
    parser.add_argument("--stage", choices=("data", "sft", "dpo", "all"), default="all")
    parser.add_argument("--smoke", action="store_true", help="10 steps per stage, to check the path")
    args = parser.parse_args()
    work = args.work.resolve()
    steps = 10 if args.smoke else 0

    seed, sft_train, pairs = (_fetch(name) for name in FILES)
    expected = json.loads((HERE / "results" / "freeze.json").read_text(encoding="utf-8"))["training_files_sha256"]
    if _sha256(pairs) != expected["dpo_pairs"]:
        sys.exit(f"{pairs} does not match the frozen DPO pairs (sha256 {expected['dpo_pairs']})")
    rows = sft_rows(index(read_jsonl(seed) + read_jsonl(sft_train), "train").values())
    _write_jsonl(work / "data" / "sft.jsonl", rows)
    shutil.copyfile(pairs, work / "data" / "dpo.jsonl")
    _say(f"SFT rows {len(rows)}; DPO pairs {sum(1 for _ in pairs.open(encoding='utf-8'))}")
    if args.stage == "data":
        return

    if args.stage in ("sft", "all"):
        base = snapshot_download(BASE_MODEL, revision=BASE_REVISION)  # Halo 1.3.0 has no revision key: pin by path
        config = _config("sft.yaml", work, base, work / "checkpoints" / "sft", work / "data" / "sft.jsonl", steps)
        _launch("sft", config, work / "sft-final")
    if args.stage in ("dpo", "all"):
        sft = work / "sft-final"
        if not sft.exists():
            sys.exit(f"{sft} is missing: run --stage sft first")
        config = _config(
            "dpo.yaml", work, str(sft.resolve()), work / "checkpoints" / "dpo", work / "data" / "dpo.jsonl", steps
        )
        _launch("dpo", config, work / "dpo-final")


if __name__ == "__main__":
    main()
