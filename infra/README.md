# Infrastructure

Portable infrastructure definitions for local containers, Kubernetes and cloud deployments. Keep credentials and deployment-specific secrets outside Git.

## Local Neo4j

`local/compose.yaml` runs Neo4j 5.26 Community bound to `127.0.0.1` only. Compose reads the password from `local/.env`, which Git ignores; `local/.env.example` shows the one variable it needs. To create it with a random password:

```bash
cd infra/local
umask 077
printf 'NEO4J_PASSWORD=%s\n' "$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')" > .env
```

Start it, then run the integration tests against it from the repository root:

```bash
docker compose -f infra/local/compose.yaml up -d --wait
set -a; . infra/local/.env; set +a
NEO4J_URI=bolt://localhost:7687 uv run --all-packages pytest tests/integration -m neo4j -v
```

The tests load a small synthetic fixture namespaced `Pytest*`/`pytest-*` and delete only those nodes afterwards. `docker compose -f infra/local/compose.yaml down` stops the container and keeps the `neo4j-data` volume; adding `-v` deletes the volume.

Docker Engine can run directly inside WSL2 Ubuntu (systemd enabled) without Docker Desktop; follow Docker's apt instructions for Ubuntu and add your user to the `docker` group. Neo4j itself needs nothing else: the same tests also pass against a Neo4j 5.26 Community tarball started on the default ports.

## Inference gateway, benchmarks and dashboard

Local inference, routing and model benchmarking using Ollama, LM Studio and LiteLLM. The console binds to loopback; do not expose it to the network.

Run from `infra/` (Python 3.12). LiteLLM runs through `uvx`, in its own environment, because its dependencies conflict with the workspace's:

```bash
uvx --python 3.12 --from 'litellm[proxy]' litellm --config gateway/config.yaml --host 127.0.0.1 --port 4000
uv run --project .. python gateway/llm_router.py 'Summarize this synthetic report'
uv run --project .. python benchmarks/run.py --models qwen2.5:1.5b --limit 10
uv run --project .. python benchmarks/lmstudio.py --model gemma-3-4b-it --limit 10
uv run --project .. uvicorn dashboard.app:app --host 127.0.0.1 --port 8765
```

Set `LITELLM_MASTER_KEY` in the local environment for the gateway and its clients; never commit it. Start the model providers separately. Set `LAB_DATA_ROOT` to an absolute external storage root. Benchmark CSVs live in `results/inference-benchmarks/` and console metadata in `state/home-ai-lab/` under that root. The shared `lab_storage` package resolves both paths. The standalone benchmark dashboard (`python dashboard/server.py`) is an alternative to the FastAPI console, not a concurrent service.

`tests/test_home_ai_lab.py` covers routing policy, classifier fallback, console request checks and persistence with faked providers. Before the directory flattening, on 2026-12-26 the gateway, router, both benchmark runners and every console page also ran against local Ollama and LM Studio. If the classifier fails or returns invalid output, the router falls back to `local-gemma-ollama`; if a provider is down, the console records a failed run. The LiteLLM version is not pinned.

## Cloud compute

See [GCP GPU inference pilot](compute/gcp/README.md) for opt-in GKE jobs. No cloud resources are created by CI.

Local shared workload: [local compute](compute/local/README.md). RunPod pilot: [RunPod](compute/runpod/README.md). Both require manual validation; no cloud deployment in CI.

## Validation

Run `uv run python infra/compute/validate.py` from the repository root. See [compute validation](compute/README.md) for optional local and read-only cloud preflight checks.
