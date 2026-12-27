"""One-shot GPU inference smoke test; emit JSON metrics to stdout."""

import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    model_id = os.environ["MODEL_ID"]
    revision = os.environ.get("MODEL_REVISION", "main")
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.float16
    ).to("cuda").eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    prompts = [
        "Explain a knowledge graph in one sentence.",
        "What is 17 plus 25? Answer with the number.",
        "Name two properties of a reproducible experiment.",
    ]
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt"
        ).to("cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        generated = output[0, inputs["input_ids"].shape[1]:]
        print(json.dumps({
            "model": model_id,
            "revision": getattr(model.config, "_commit_hash", revision),
            "gpu": torch.cuda.get_device_name(),
            "prompt": prompt,
            "answer": tokenizer.decode(generated, skip_special_tokens=True),
            "load_seconds": load_seconds,
            "wall_ms": elapsed * 1000,
            "tokens": len(generated),
            "tokens_per_second": len(generated) / elapsed,
            "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
        }), flush=True)


if __name__ == "__main__":
    main()
