# Local compute

From the repository root, run:

```bash
uv run python infra/compute/local/runner.py --inspect
ollama ps
```

Load an Ollama model first. Its PROCESSOR column and /api/ps size_vram describe actual offloading; PyTorch CUDA/XPU availability is independent of Ollama's Vulkan support. LM Studio acceleration must be checked in its own runtime. Existing gateway and benchmark commands are unchanged.

For the shared PyTorch workload use a separate environment with PyTorch and Transformers 4.48.3 installed (choose the PyTorch build appropriate to your hardware). Do not alter the workspace lock for this pilot.

```bash
python infra/compute/local/runner.py --device auto
```

Auto selects CUDA, then XPU, then CPU. Explicit device requests fail if unavailable. CPU uses FP32; accelerator uses FP16. Intel XPU support depends on hardware, drivers and PyTorch build; Iris Xe is not assumed supported. Compare precision and model revision before comparing performance.
