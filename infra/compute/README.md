# Compute validation

Run from the repository root after uv sync --all-packages.

```bash
uv run python infra/compute/validate.py
uv run python infra/compute/validate.py local
```

The default checks Python syntax, YAML, bounded Kubernetes job configuration,
offline tests and Ruff. Local inspection queries Ollama and checks PyTorch
availability; load a model first to see offloading. Missing providers are
reported, not treated as proof of working hardware.

Optional read-only cloud preflight (authenticate and export the relevant
environment variables first):

```bash
uv run python infra/compute/validate.py gcp
uv run python infra/compute/validate.py runpod
```

GCP preflight reports project, billing, enabled APIs and regional quotas;
it does not guarantee GPU availability. RunPod preflight lists pods without
creating or deleting them. Neither submits paid jobs. Live inference and
cleanup remain explicit manual steps in each backend README.

Do not paste credentials into logs or commit them. Review cloud outputs before
sharing. These checks are not a substitute for real inference validation.
