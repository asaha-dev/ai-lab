"""Validated harness configuration, one YAML file per project.

Each project owns its configuration (endpoint, models, tasks, budget, telemetry).
The harness knows nothing about any project; it only validates and applies this.
Secrets are never stored here: the API key is read from the environment variable
named in `endpoint.api_key_env`.
"""

from __future__ import annotations

import fnmatch
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

BASE_URL_ENV = "LAB_LLM_BASE_URL"  # overrides endpoint.base_url, e.g. on a GPU cluster
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(ValueError):
    """The configuration is missing, malformed or inconsistent."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EndpointConfig(_Frozen):
    """One OpenAI-compatible endpoint: a LiteLLM proxy, Ollama, vLLM or a provider."""

    base_url: str = Field(min_length=1)
    api_key_env: str | None = None  # None for endpoints without auth (local Ollama)
    timeout_seconds: float = Field(120.0, gt=0)
    max_retries: int = Field(2, ge=0, le=10)  # transport retries inside the client
    max_concurrency: int = Field(4, ge=1, le=1024)  # parallel requests per run
    # Extra request headers, e.g. a gateway subscription key; use ${VAR} for secrets.
    headers: dict[str, str] = Field(default_factory=dict)
    ca_bundle: Path | None = None  # custom CA certificates, e.g. behind a TLS proxy


class ModelConfig(_Frozen):
    """A model alias as the endpoint knows it, with its price for budgeting."""

    provider: str = "openai"  # gen_ai.provider.name in traces
    input_usd_per_mtok: float = Field(0.0, ge=0)
    output_usd_per_mtok: float = Field(0.0, ge=0)

    @property
    def paid(self) -> bool:
        return self.input_usd_per_mtok > 0 or self.output_usd_per_mtok > 0

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_usd_per_mtok
            + output_tokens * self.output_usd_per_mtok
        ) / 1_000_000


class TaskConfig(_Frozen):
    """Runtime settings for one task; the prompt and schema live in code."""

    models: list[str] = Field(min_length=1)  # tried in order
    max_output_tokens: int = Field(256, gt=0)
    temperature: float = Field(0.0, ge=0, le=2)
    attempts_per_model: int = Field(2, ge=1, le=5)  # first try plus retries
    # Tools offered to the model, by registry name: plugin and project tools by
    # name, MCP tools as "server.tool". Tools defined on the Task are added.
    tools: list[str] = Field(default_factory=list)
    max_steps: int = Field(6, ge=1, le=50)  # model turns per item and model
    max_tool_calls: int = Field(10, ge=0, le=200)  # per item and model
    tool_timeout_seconds: float = Field(30.0, gt=0)
    tool_result_max_chars: int = Field(8000, ge=100)
    # Turn off for tasks whose tools return live data that should not be reused.
    cache: bool = True


class McpServerConfig(_Frozen):
    """An MCP server, started locally (`command`) or reached over HTTP (`url`).

    Only the tools listed in `tools` are ever offered to a model. `read_only`
    is the owner's statement about those tools; servers' own hints are not
    trusted for this.
    """

    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    tools: list[str] = Field(min_length=1)
    read_only: bool = True
    timeout_seconds: float = Field(30.0, gt=0)

    @model_validator(mode="after")
    def _one_transport(self) -> McpServerConfig:
        if (self.command is None) == (self.url is None):
            raise ValueError("set exactly one of command or url")
        return self


class BudgetConfig(_Frozen):
    """Limits over a rolling window, plus a wall-clock cap per run.

    Paid models need both a positive `max_cost_usd` and a matching
    `allowed_models` pattern, so a configuration slip cannot start spending.
    """

    window_days: int = Field(7, gt=0)
    max_tokens: int | None = Field(None, gt=0)
    max_calls: int | None = Field(None, gt=0)
    max_cost_usd: float = Field(0.0, ge=0)
    allowed_models: list[str] = Field(default_factory=lambda: ["*"])
    allow_write_tools: bool = False  # tools not declared read-only are refused
    max_run_minutes: float | None = Field(None, gt=0)

    def allows(self, model: str) -> bool:
        return any(fnmatch.fnmatchcase(model, p) for p in self.allowed_models)


class TelemetryConfig(_Frozen):
    """Where traces go. `otlp` uses the standard OTEL_EXPORTER_OTLP_* variables."""

    exporter: Literal["none", "jsonl", "otlp"] = "jsonl"
    capture_content: bool = False  # prompts and outputs in spans: opt-in


class HarnessConfig(_Frozen):
    project: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    state_dir: Path  # ledger, cache and local traces
    endpoint: EndpointConfig
    models: dict[str, ModelConfig]
    tasks: dict[str, TaskConfig]
    budget: BudgetConfig = BudgetConfig()
    telemetry: TelemetryConfig = TelemetryConfig()
    mcp_servers: dict[str, McpServerConfig] = Field(default_factory=dict)
    # Entry points in the "lab_llm.tools" group to load; nothing loads implicitly.
    plugins: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _models_declared(self) -> HarnessConfig:
        # Every model a task may call must be declared, so its price is explicit.
        missing = sorted(
            {m for t in self.tasks.values() for m in t.models} - self.models.keys()
        )
        if missing:
            raise ValueError(f"tasks use undeclared models: {', '.join(missing)}")
        for server in self.mcp_servers:
            if not re.fullmatch(r"[a-zA-Z0-9-]+", server):
                raise ValueError(f"MCP server name {server!r}: letters, digits, -")
        for name, task in self.tasks.items():
            for ref in task.tools:
                server, dot, tool = ref.partition(".")
                if not dot:
                    continue  # a plugin or project tool, resolved at run time
                if server not in self.mcp_servers:
                    raise ValueError(f"task {name}: unknown MCP server in {ref!r}")
                if tool not in self.mcp_servers[server].tools:
                    raise ValueError(
                        f"task {name}: {ref!r} is not in the server's tools allowlist"
                    )
        return self


def _expand(value: object, env: Mapping[str, str], where: str) -> object:
    if isinstance(value, str):

        def repl(m: re.Match[str]) -> str:
            name = m.group(1)
            if name not in env:
                raise ConfigError(f"{where}: environment variable {name} is not set")
            return env[name]

        return _VAR.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand(v, env, f"{where}.{k}") for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, env, where) for v in value]
    return value


def parse_config(
    raw: Mapping[str, object], env: Mapping[str, str] | None = None
) -> HarnessConfig:
    """Validate a mapping, expanding ${VAR} references and applying env overrides."""
    env = os.environ if env is None else env
    data = _expand(dict(raw), env, "config")
    assert isinstance(data, dict)
    if BASE_URL_ENV in env:
        endpoint = dict(data.get("endpoint") or {})
        endpoint["base_url"] = env[BASE_URL_ENV]
        data["endpoint"] = endpoint
    try:
        return HarnessConfig.model_validate(data)
    except ValidationError as e:
        raise ConfigError(str(e)) from e


def load_config(path: Path, env: Mapping[str, str] | None = None) -> HarnessConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping")
    try:
        return parse_config(raw, env)
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from e
