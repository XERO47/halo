"""Transcribe a local recording, with optional cleanup."""
import argparse
import json
from time import perf_counter


def transcribe(audio, model_name, device, compute_type, offline):
    from faster_whisper import WhisperModel

    model = WhisperModel(
        model_name, device=device, compute_type=compute_type, local_files_only=offline,
    )
    start = perf_counter()
    segments, _ = model.transcribe(
        audio, language="en", beam_size=5, condition_on_previous_text=False,
    )
    text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
    return {"raw": text, "asr_latency_ms": round((perf_counter() - start) * 1000, 2)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audio")
    cli.add_argument("--model", default="base.en", help="Recognition checkpoint")
    cli.add_argument("--cleanup-model", help="Optional local cleanup checkpoint or Hugging Face ID")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--compute-type", default="int8")
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()

    result = transcribe(args.audio, args.model, args.device, args.compute_type, args.offline)
    if args.cleanup_model and result["raw"]:
        from .corpus import prompt
        from .inference import CleanupModel

        cleanup = CleanupModel(args.cleanup_model, device=args.device, offline=args.offline)
        text, latency = cleanup.generate(prompt(result))
        result.update(text=text[0], cleanup_latency_ms=latency)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
