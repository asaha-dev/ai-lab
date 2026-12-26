"""Model-agnostic harness for structured LLM tasks.

A project supplies a configuration file (endpoint, models, tasks, budget,
telemetry) and `Task` definitions (prompt and output schema); the harness runs
them with caching, budget enforcement, validation, retry, model fallback and
OpenTelemetry traces. See the package README for the design.
"""

import os
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager

from opentelemetry.sdk.trace import TracerProvider

from .budget import (
    Budget,
    BudgetExceeded,
    Ledger,
    ModelNotAllowed,
    SQLiteLedger,
    Usage,
)
from .cache import Cache, SQLiteCache
from .client import (
    ChatRequest,
    ChatResponse,
    ModelClient,
    ModelError,
    OpenAICompatibleClient,
    ToolCall,
)
from .config import ConfigError, HarnessConfig, load_config, parse_config
from .mcp_tools import open_mcp_tools
from .runner import Outcome, Result, Runner
from .task import Task
from .telemetry import TRACER_NAME, agent_span, tracer_provider
from .tools import Tool, ToolError, add_tool, function_tool, load_plugin_tools

__all__ = [
    "Budget",
    "BudgetExceeded",
    "Cache",
    "ChatRequest",
    "ChatResponse",
    "ConfigError",
    "HarnessConfig",
    "Ledger",
    "ModelClient",
    "ModelError",
    "ModelNotAllowed",
    "OpenAICompatibleClient",
    "Outcome",
    "Result",
    "Runner",
    "Task",
    "Tool",
    "TracerProvider",
    "ToolCall",
    "ToolError",
    "Usage",
    "agent_span",
    "function_tool",
    "load_config",
    "open_harness",
    "parse_config",
]


@asynccontextmanager
async def open_harness(
    config: HarnessConfig,
    *,
    client: ModelClient | None = None,
    tools: Iterable[Tool] = (),
    ledger: Ledger | None = None,
    cache: Cache | None = None,
    provider: TracerProvider | None = None,
) -> AsyncIterator[Runner]:
    """Wire collaborators from configuration and close them afterwards.

    Each collaborator can be replaced: a client for a gateway that is not
    OpenAI-compatible, a shared ledger and cache for many workers, a tracer
    provider with an organisation's exporter. `tools` adds project tools to the
    registry alongside plugin tools (`plugins`) and MCP tools (`mcp_servers`).
    """
    registry = load_plugin_tools(config.plugins)
    for tool in tools:
        add_tool(registry, tool.name, tool)
    requested = {name for task in config.tasks.values() for name in task.tools}
    state = config.state_dir / config.project
    owned: list[SQLiteLedger | SQLiteCache] = []
    if ledger is None:
        ledger = SQLiteLedger(state / "ledger.sqlite")
        owned.append(ledger)
    if cache is None:
        cache = SQLiteCache(state / "cache.sqlite")
        owned.append(cache)
    own_provider = provider is None
    if provider is None:
        provider = tracer_provider(config.telemetry, state, f"lab-llm.{config.project}")
    if client is None:
        client = _default_client(config)
    try:
        async with open_mcp_tools(config.mcp_servers, requested) as mcp:
            for key, tool in mcp.items():
                add_tool(registry, key, tool)
            budget = Budget(config.budget, config.models, ledger, config.project)
            yield Runner(
                config,
                client,
                budget,
                cache,
                provider.get_tracer(TRACER_NAME),
                tools=registry,
            )
    finally:
        await client.aclose()
        if own_provider:
            provider.shutdown()
        for store in owned:
            store.close()


def _default_client(config: HarnessConfig) -> OpenAICompatibleClient:
    key = None
    if config.endpoint.api_key_env is not None:
        key = os.environ.get(config.endpoint.api_key_env)
        if not key:
            raise ConfigError(
                f"environment variable {config.endpoint.api_key_env} is not set"
            )
    return OpenAICompatibleClient(
        config.endpoint.base_url,
        key,
        timeout_seconds=config.endpoint.timeout_seconds,
        max_retries=config.endpoint.max_retries,
        headers=config.endpoint.headers,
        ca_bundle=config.endpoint.ca_bundle,
    )
