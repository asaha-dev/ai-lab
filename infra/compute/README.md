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

## Profiles and reports

Use `--profile quick|regression|preflight|smoke|benchmark|stress|resilience|full` and `--backend local|gcp|runpod|all`. Quick runs offline checks; regression additionally runs non-Neo4j tests; preflight is read-only; resilience currently tests offline lifecycle guards. Smoke, benchmark and stress are reserved for manual execution and return a nonzero partial result rather than pretending to pass. Full runs offline/regression/preflight and reports missing live checks. No profile provisions resources. Add `--report` to save a versioned JSON report under LAB_DATA_ROOT/results/validation/<backend>/; unavailable model, hardware, precision and cost fields are null. Reports contain no raw cloud responses or secrets.

```bash
uv run python infra/compute/validate.py --profile quick --report
uv run python infra/compute/validate.py --profile regression --report
uv run python infra/compute/validate.py --profile preflight --backend local --report
```
