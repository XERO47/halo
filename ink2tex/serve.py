"""Live Ink2TeX demo on Modal: the drawing page and a transcription endpoint, base model and fine-tuned side by side.

  python -m modal deploy ink2tex/serve.py      # prints the URL; open it, draw, press Transcribe
  python -m modal app stop ink2tex-demo        # take it down

One L4 holds one copy of the base model with the adapter attached; the base answer runs with the adapter disabled.
At most one container, which shuts down after five idle minutes. Weights come from the ink2tex-runs volume.
Imports sit inside functions on purpose: torch, peft and fastapi exist only in the image.
"""

import threading
from pathlib import Path

import modal

from ink2tex.modal_app import halo_base, volume

# v2 (all eligible digits plus UJI symbols), then the operators-kit continuation trained on v2 merged into the base.
# LoRA deltas add, so both active on the original base equal the continuation on the merged v2 weights.
ADAPTERS = {
    "v2": "/mnt/halo/checkpoints/sft-full-r64/checkpoint-2284",
    "ops": "/mnt/halo/checkpoints/ops-v2/checkpoint-59",
}
LEDE = (
    '<p class="lede">A text-only language model reads pen trajectories and writes LaTeX. This live model is '
    "Nemotron-Mini-4B-Instruct fine-tuned with LoRA in Halo on real handwritten digits and symbols: numbers, powers, "
    "stacked fractions, <code>+ − × * / ÷</code>, decimals, <code>&lt; &gt; :</code>, percent and "
    "parentheses with two operands of one or two digits. The arrangements are generated; the ink is human.</p>"
)
HWRT_CREDIT = (
    " Operator strokes: HWRT database of handwritten symbols (Thoma, 2015; includes Detexify data), ODbL 1.0."
)
SPACE = Path(__file__).parent / "space"
SYSTEM = (
    "Transcribe pen strokes as LaTeX. Coordinates are x,y on a 64 by 64 grid with origin at the top left. "
    "A slash marks a pen lift. Return only the expression. Use braces for exponents and fractions and a space "
    "after \\times. Preserve the written digits."
)
MAX_INK_CHARS = 6000

app = modal.App("ink2tex-demo")
image = (
    halo_base.pip_install("fastapi[standard]").add_local_python_source("ink2tex").add_local_dir(SPACE, "/root/space")
)


@app.cls(image=image, gpu="L4", volumes={"/mnt/halo": volume}, max_containers=1, scaledown_window=300, timeout=600)
@modal.concurrent(max_inputs=4)
class Demo:
    @modal.enter()
    def load(self) -> None:
        import torch  # noqa: PLC0415
        from huggingface_hub import snapshot_download  # noqa: PLC0415
        from peft import PeftModel  # noqa: PLC0415
        from transformers import AutoModelForCausalLM  # noqa: PLC0415

        from ink2tex.base_model import BASE_MODEL, BASE_REVISION  # noqa: PLC0415
        from ink2tex.transcribe import load_tokenizer  # noqa: PLC0415

        base = snapshot_download(
            BASE_MODEL,
            revision=BASE_REVISION,
            allow_patterns=["config.json", "pytorch_model.bin", "tokenizer*", "special_tokens_map.json"],
        )
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa")
        model = PeftModel.from_pretrained(model, ADAPTERS["v2"], adapter_name="v2")
        model.load_adapter(ADAPTERS["ops"], adapter_name="ops")
        model.base_model.set_adapter(list(ADAPTERS))
        self.model = model.cuda().eval()
        self.tokenizer = load_tokenizer(base)
        self.lock = threading.Lock()

    def _run(self, ink: str) -> dict:
        from ink2tex.latex_eval import extract_answer  # noqa: PLC0415
        from ink2tex.transcribe import transcribe  # noqa: PLC0415

        items = [{"id": "q", "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ink}]}]
        with self.lock:
            with self.model.disable_adapter():
                base = transcribe(self.model, self.tokenizer, items)["q"]
            tuned = transcribe(self.model, self.tokenizer, items)["q"]
        return {
            "base": extract_answer(base),
            "finetuned": extract_answer(tuned),
            "base_raw": base,
            "finetuned_raw": tuned,
        }

    @modal.asgi_app()
    def web(self):
        import re  # noqa: PLC0415

        from fastapi import Body, FastAPI, HTTPException  # noqa: PLC0415
        from fastapi.middleware.cors import CORSMiddleware  # noqa: PLC0415
        from fastapi.responses import FileResponse, HTMLResponse  # noqa: PLC0415

        api = FastAPI()
        api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["POST", "GET"], allow_headers=["*"])
        page = Path("/root/space/demo.html").read_text(encoding="utf-8")
        page = page.replace('inferUrl: ""', 'inferUrl: "transcribe"').replace(
            '<a href="index.html">', '<a href="https://huggingface.co/spaces/hemlo231/ink2tex">'
        )
        start = page.index('<p class="lede">')
        page = page[:start] + LEDE + page[page.index("</p>", start) + 4 :]
        page = page.replace('"Fine-tuned with Halo"', '"Fine-tuned with Halo (v2 + operators)"')
        page = page.replace("<th>Fine-tuned</th>", "<th>Fine-tuned v1 (stored)</th>")
        page = page.replace('<span id="links"></span>', HWRT_CREDIT + ' <span id="links"></span>')

        @api.get("/")
        def index() -> HTMLResponse:
            return HTMLResponse(page)

        @api.get("/{name}")
        def asset(name: str) -> FileResponse:
            if name not in {"ink_encode.js", "examples.json"}:
                raise HTTPException(404)
            return FileResponse(f"/root/space/{name}")

        @api.post("/transcribe")
        def transcribe_ink(ink: str = Body(embed=True)) -> dict:
            ink = ink.strip()
            if not ink or len(ink) > MAX_INK_CHARS or not re.fullmatch(r"[0-9, /]+", ink):
                raise HTTPException(400, "ink must be 'x,y x,y / x,y ...' with integers, at most 6000 characters")
            return self._run(ink)

        return api
