# lab_llm

A small, model-agnostic harness for structured LLM tasks. A project defines a task (a versioned prompt and the Pydantic schema its output must satisfy) and a configuration file (endpoint, models, budget, telemetry); the harness runs the task over many items with caching, budget enforcement, validation, retry, model fallback and OpenTelemetry traces.

It deliberately does not plan, call tools or orchestrate agents. Agent code can use `agent_span` so its work, and its subagents' work, appears in the same execution graph.

## How it works

```
project config (YAML) + Task (prompt, schema)
              │
              ▼
Runner ── for each item, for each model in order:
   │        cache hit? → done
   │        budget.reserve()  → BudgetExceeded stops new calls
   │        client.complete() → ModelError: next model
   │        validate output   → invalid: retry once with the error, then next model
   │        all models failed → abstain (no guessed label)
   │
   ├── Budget ── SQLite ledger of actual calls, tokens and cost (rolling window)
   ├── Cache ─── SQLite, validated outputs keyed on task, version, model and prompt
   └── Traces ── OpenTelemetry spans: run → item → chat (GenAI conventions)
              │
              ▼
OpenAI-compatible endpoint: LiteLLM proxy, Ollama, vLLM, SGLang or a provider
```

Results come back in input order with an outcome per item: `ok`, `abstained`, `budget_exhausted` or `deadline`. Items that were not attempted are reported, not dropped.

## Design decisions

- **One model interface.** The harness speaks only the OpenAI-compatible chat completions API. Which model or machine answers is configuration: a LiteLLM proxy for routing and provider keys, Ollama on a laptop, vLLM on GPUs, or a hosted provider. LiteLLM runs as a separate proxy, not as a library, to keep its dependency tree out of this package.
- **Structured outputs.** Each request carries the output's JSON Schema (`response_format: json_schema`); the reply is still validated with Pydantic, because not every server enforces the schema. One retry includes the validation errors; then the next model is tried; then the item is abstained.
- **Budgets before calls.** Each call reserves its worst case (estimated input plus the output cap) before it starts, so concurrent calls cannot overshoot, then settles with actual usage. Limits cover calls, tokens and cost over a rolling window of days, plus a wall-clock cap per run. Paid models need both a positive `max_cost_usd` and a matching `allowed_models` pattern. Keep provider-side spending limits as the outer limit.
- **Ledger separate from traces.** The ledger is the accounting record; telemetry can be sampled, exported elsewhere or switched off without affecting budgets.
- **OpenTelemetry GenAI conventions.** Spans use the `gen_ai.*` attributes from [semantic-conventions-genai](https://github.com/open-telemetry/semantic-conventions-genai). They are at Development stability, so every name lives in `telemetry.py`. Prompt and output content is recorded only with `telemetry.capture_content: true`.
- **No global state.** The runner receives its client, budget, cache and tracer; `open_harness` wires the real ones from configuration and closes them.

## Configuration

Each project keeps its own file. `${VAR}` references are expanded from the environment, and `LAB_LLM_BASE_URL` overrides the endpoint.

```yaml
project: research-landscape
state_dir: ${LAB_DATA_ROOT}/state/llm          # ledger, cache, local traces
endpoint:
  base_url: http://127.0.0.1:4000/v1            # LiteLLM proxy
  api_key_env: LITELLM_MASTER_KEY               # name only; never the key
  max_concurrency: 4
models:                                         # every model a task uses
  local-qwen-small: {provider: ollama}
  local-gemma-ollama: {provider: ollama}
tasks:
  publication_tags:
    models: [local-qwen-small, local-gemma-ollama]   # tried in order
    max_output_tokens: 200
budget:
  window_days: 7
  max_tokens: 2000000
  max_calls: 5000
  max_cost_usd: 0                               # local models only
  allowed_models: ["local-*"]
  max_run_minutes: 120
telemetry:
  exporter: jsonl                               # none | jsonl | otlp
```

## Usage

```python
from typing import Literal
from pydantic import BaseModel
from lab_llm import Task, load_config, open_harness


class Tags(BaseModel):
    modality: Literal["small_molecule", "protein", "cell", "imaging", "text", "other"]


task = Task(
    name="publication_tags",
    version="v1",
    system="Label the paper. Reply with JSON.",
    render=lambda title: f"Title: {title}",
    output=Tags,
)

async with open_harness(load_config(path)) as runner:
    results = await runner.run(task, [("pmid:1", "A protein language model ...")])
```

## Tools and MCP

A task can let the model call tools before it gives its final answer. A tool is a name, a description, a JSON Schema for its arguments and an async function that returns text. `function_tool` builds one from a Python function and a Pydantic argument model, and validates the arguments before the function runs. Tools come from three places, and a task only sees the ones it names:

- tools passed to the `Task` itself, or to `open_harness(config, tools=[...])` for the project;
- plugins: a separate package exposes a function in the `lab_llm.tools` entry-point group, and the project lists its name under `plugins`. Nothing loads implicitly;
- MCP servers under `mcp_servers`, started over stdio (`command`) or reached over HTTP (`url`). Each server has an explicit `tools` allowlist, and a task refers to them as `server.tool`. Only the servers a task uses are started.

```yaml
mcp_servers:
  trials:
    command: uvx
    args: [some-trials-mcp-server]
    tools: [search_trials]     # nothing else from this server is offered
    read_only: true
tasks:
  enrich:
    models: [local-small]
    tools: [trials.search_trials]
    max_steps: 6               # model turns per item and model
    max_tool_calls: 10
    tool_timeout_seconds: 30
    cache: false               # live data should not be reused
```

The runner loops until the model answers without tool calls, and validates that answer against the output schema as before. Each tool call becomes an `execute_tool {name}` span under the item span, with the OpenTelemetry GenAI tool attributes. Arguments and results are recorded only when `capture_content` is on. A failing, slow or unknown tool does not end the run: the error goes back to the model as the tool result and is marked on the span. Tools are read-only unless declared otherwise, and the run refuses write tools unless `budget.allow_write_tools` is set. Tool output, MCP output in particular, is treated as untrusted data and returned to the model only as a tool result.

Every collaborator can be replaced through `open_harness`: `client` (any `ModelClient`), `ledger` and `cache` (for example a shared database across workers) and `provider` (an OpenTelemetry tracer provider with your own exporter). The endpoint also takes `headers` and `ca_bundle` for gateways that need them.

Local small models are weak at native tool calling. On the CPU laptop, `qwen2.5:1.5b` answered without calling the tool, and `qwen3:4b` spent its whole token allowance reasoning, with or without thinking turned off. The tool loop is covered by tests with a scripted client and an in-process MCP server; using it live needs a model that calls tools reliably.

## Viewing traces

`jsonl` writes spans to `state_dir/<project>/traces.jsonl`. For a trace viewer, install `lab-llm[otlp]`, set `telemetry.exporter: otlp` and point the standard `OTEL_EXPORTER_OTLP_ENDPOINT` at any OTLP receiver: a local MLflow server (`mlflow server`, which ingests the GenAI conventions), Jaeger or Arize Phoenix on a laptop, or an OpenTelemetry Collector or cloud trace service in production.

## Running on GPUs

The harness is a client; the GPUs belong to the model server. On a multi-GPU machine or cluster (for example GKE with a GPU node pool), serve the model with vLLM or SGLang, which expose the same OpenAI-compatible API, and set `LAB_LLM_BASE_URL` to that server or to a LiteLLM proxy in front of it. Raise `endpoint.max_concurrency` so the server can batch requests; throughput comes from concurrent requests, not from the client.

The SQLite ledger and cache are local to one process. Several workers can each run their own state against shards of the items. One budget across many workers needs a shared ledger (for example PostgreSQL behind the `Ledger` protocol), which is not implemented yet.

## Tests

```bash
uv run pytest -q tests/test_llm_harness.py
uv run mypy --namespace-packages packages/llm/src
```

The tests use a scripted fake model and a mocked HTTP transport; they make no network calls. `mypy` runs with namespace packages because `opentelemetry` is one; the workspace default turns them off so the repository's `datasets/` folder does not shadow Hugging Face `datasets`.
