"""Run the shared inference workload locally or inspect Ollama acceleration."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "xpu"], default="auto")
    args = parser.parse_args()
    if args.inspect:
        try:
            with urlopen("http://127.0.0.1:11434/api/ps", timeout=5) as response:
                models = json.load(response).get("models", [])
            print(json.dumps({"ollama_loaded_models": models}, indent=2))
        except OSError as exc:
            print(f"Ollama unavailable: {exc}", file=sys.stderr)
        try:
            import torch

            print(json.dumps({
                "cuda": torch.cuda.is_available(),
                "xpu": hasattr(torch, "xpu") and torch.xpu.is_available(),
            }))
        except ImportError:
            print("PyTorch not installed in this environment")
        return
    script = Path(__file__).resolve().parents[2] / "containers/inference/inference.py"
    env = dict(os.environ, MODEL_ID=args.model, INFERENCE_DEVICE=args.device)
    subprocess.run([sys.executable, str(script)], env=env, check=True)


if __name__ == "__main__":
    main()
