from time import perf_counter

from .corpus import index, prompt, read_jsonl, write_jsonl


class CleanupModel:
    def __init__(self, model_name, device="cpu", offline=False, adapter=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=offline)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, local_files_only=offline)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter, local_files_only=offline)
        self.model.to(device).eval()

    def generate(self, messages, samples=1, temperature=0.8, max_new_tokens=128):
        encoded = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self.device)
        if samples > 1:
            sampling = {"do_sample": True, "temperature": temperature, "num_return_sequences": samples}
        else:
            sampling = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        start = perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(
                **encoded, max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id, **sampling,
            )
        if str(self.device).startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        tail = output[:, encoded["input_ids"].shape[1] :]
        strings = [text.strip() for text in self.tokenizer.batch_decode(tail, skip_special_tokens=True)]
        return strings, round((perf_counter() - start) * 1000, 2)


def predict(args):
    import torch

    if args.samples < 1 or args.max_new_tokens < 1 or args.temperature <= 0:
        raise ValueError("Samples, token budget, and temperature must be positive")
    if args.samples > 1 and args.split != "train":
        raise ValueError("Collect GRPO samples on the training split only")

    cases = index(read_jsonl(args.cases), args.split)
    torch.manual_seed(args.seed)
    model = CleanupModel(args.model, args.device, args.offline, args.adapter)
    rows = []
    for key, case in cases.items():
        strings, latency = model.generate(prompt(case), args.samples, args.temperature, args.max_new_tokens)
        row = {"id": key, "latency_ms": latency}
        row.update({"candidates": strings} if args.samples > 1 else {"text": strings[0]})
        rows.append(row)
    write_jsonl(args.out, rows)
