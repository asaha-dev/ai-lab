"""One-shot GPU inference smoke test; emit JSON metrics to stdout."""

import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    device = os.environ.get("INFERENCE_DEVICE", "cuda")
    xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "xpu" if xpu else "cpu"
    if device not in {"cpu", "cuda", "xpu"}:
        raise ValueError(f"Unknown device: {device}")
    if (device == "cuda" and not torch.cuda.is_available()) or (device == "xpu" and not xpu):
        raise RuntimeError(f"{device} unavailable")
    accelerator = getattr(torch, device) if device != "cpu" else None
    dtype = torch.float32 if device == "cpu" else torch.float16
    model_id = os.environ["MODEL_ID"]
    revision = os.environ.get("MODEL_REVISION", "main")
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=dtype
    ).to(device).eval()
    if accelerator is not None:
        accelerator.synchronize()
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
        ).to(device)
        if accelerator is not None:
            accelerator.reset_peak_memory_stats()
        if accelerator is not None:
            accelerator.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        if accelerator is not None:
            accelerator.synchronize()
        elapsed = time.perf_counter() - start
        generated = output[0, inputs["input_ids"].shape[1]:]
        print(json.dumps({
            "model": model_id,
            "revision": getattr(model.config, "_commit_hash", revision),
            "device": device,
            "gpu": accelerator.get_device_name() if accelerator is not None else None,
            "dtype": str(dtype),
            "prompt": prompt,
            "answer": tokenizer.decode(generated, skip_special_tokens=True),
            "load_seconds": load_seconds,
            "wall_ms": elapsed * 1000,
            "tokens": len(generated),
            "tokens_per_second": len(generated) / elapsed,
            "peak_allocated_vram_bytes": accelerator.max_memory_allocated() if accelerator is not None else None,
        }), flush=True)


if __name__ == "__main__":
    main()
