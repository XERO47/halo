"""Live Ink2TeX demo on Modal: the drawing page and a transcription endpoint, base model and fine-tuned side by side.

  python -m modal deploy ink2tex/serve.py      # prints the URL; open it, draw, press Transcribe
  python -m modal app stop ink2tex-demo        # take it down

One L4 holds one copy of the base model with two adapters: each request answers with both disabled (base), with v2
(submitted) and with v2 plus the operator round. The model loads in a background thread, so the page is served at
once and GET /warm reports readiness. At most one container, which shuts down after five idle minutes.
Imports sit inside functions on purpose: torch, peft and fastapi exist only in the image.
"""

import threading
from pathlib import Path

import modal

from ink2tex.modal_app import halo_base, volume

# v2 (all eligible digits plus UJI symbols; the submitted model), and the operators-kit continuation trained on v2
# merged into the base. LoRA deltas add, so both active on the original base equal the continuation on merged v2.
ADAPTERS = {
    "v2": "/mnt/halo/checkpoints/sft-full-r64/checkpoint-2284",
    "ops": "/mnt/halo/checkpoints/ops-v2/checkpoint-59",
}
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
    def start(self) -> None:
        """Load in the background, so the page is served at once and ``/warm`` can report progress."""
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.error = ""
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        import torch  # noqa: PLC0415
        from huggingface_hub import snapshot_download  # noqa: PLC0415
        from peft import PeftModel  # noqa: PLC0415
        from transformers import AutoModelForCausalLM  # noqa: PLC0415

        from ink2tex.base_model import BASE_MODEL, BASE_REVISION  # noqa: PLC0415
        from ink2tex.transcribe import load_tokenizer  # noqa: PLC0415

        try:
            base = snapshot_download(
                BASE_MODEL,
                revision=BASE_REVISION,
                allow_patterns=["config.json", "pytorch_model.bin", "tokenizer*", "special_tokens_map.json"],
            )
            model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa")
            model = PeftModel.from_pretrained(model, ADAPTERS["v2"], adapter_name="v2")
            model.load_adapter(ADAPTERS["ops"], adapter_name="ops")
            self.model = model.cuda().eval()
            self.tokenizer = load_tokenizer(base)
        except Exception as error:  # surfaced through /warm and /transcribe instead of a silent hang
            self.error = f"{type(error).__name__}: {error}"
            raise
        finally:
            self.ready.set()

    def _run(self, ink: str) -> dict:
        from ink2tex.latex_eval import extract_answer  # noqa: PLC0415
        from ink2tex.transcribe import transcribe  # noqa: PLC0415

        if not self.ready.wait(timeout=540) or self.error:
            raise RuntimeError(self.error or "model still loading")
        items = [{"id": "q", "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ink}]}]
        raw = {}
        with self.lock:
            with self.model.disable_adapter():
                raw["base"] = transcribe(self.model, self.tokenizer, items)["q"]
            self.model.base_model.set_adapter(["v2"])
            raw["finetuned"] = transcribe(self.model, self.tokenizer, items)["q"]
            self.model.base_model.set_adapter(list(ADAPTERS))
            raw["operators"] = transcribe(self.model, self.tokenizer, items)["q"]
        return {**{k: extract_answer(v) for k, v in raw.items()}, "raw": raw}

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

        @api.get("/")
        def index() -> HTMLResponse:
            return HTMLResponse(page)

        @api.get("/warm")
        def warm() -> dict:
            return {"ready": self.ready.is_set() and not self.error, "error": self.error}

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
