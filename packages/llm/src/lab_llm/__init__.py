"""Model-agnostic harness for structured LLM tasks.

A project supplies a configuration file (endpoint, models, tasks, budget,
telemetry) and `Task` definitions (prompt and output schema); the harness runs
them with caching, budget enforcement, validation, retry, model fallback and
OpenTelemetry traces. See the package README for the design.
"""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from .budget import Budget, BudgetExceeded, ModelNotAllowed, SQLiteLedger, Usage
from .cache import SQLiteCache
from .client import (
    ChatRequest,
    ChatResponse,
    ModelClient,
    ModelError,
    OpenAICompatibleClient,
)
from .config import ConfigError, HarnessConfig, load_config, parse_config
from .runner import Outcome, Result, Runner
from .task import Task
from .telemetry import TRACER_NAME, agent_span, tracer_provider

__all__ = [
    "Budget",
    "BudgetExceeded",
    "ChatRequest",
    "ChatResponse",
    "ConfigError",
    "HarnessConfig",
    "ModelClient",
    "ModelError",
    "ModelNotAllowed",
    "OpenAICompatibleClient",
    "Outcome",
    "Result",
    "Runner",
    "Task",
    "Usage",
    "agent_span",
    "load_config",
    "open_harness",
    "parse_config",
]


@asynccontextmanager
async def open_harness(
    config: HarnessConfig, client: ModelClient | None = None
) -> AsyncIterator[Runner]:
    """Wire the real collaborators from configuration and close them afterwards."""
    key = None
    if config.endpoint.api_key_env is not None:
        key = os.environ.get(config.endpoint.api_key_env)
        if not key:
            raise ConfigError(
                f"environment variable {config.endpoint.api_key_env} is not set"
            )
    client = client or OpenAICompatibleClient(
        config.endpoint.base_url,
        key,
        timeout_seconds=config.endpoint.timeout_seconds,
        max_retries=config.endpoint.max_retries,
    )
    state = config.state_dir / config.project
    ledger = SQLiteLedger(state / "ledger.sqlite")
    cache = SQLiteCache(state / "cache.sqlite")
    provider = tracer_provider(config.telemetry, state, f"lab-llm.{config.project}")
    budget = Budget(config.budget, config.models, ledger, config.project)
    try:
        yield Runner(config, client, budget, cache, provider.get_tracer(TRACER_NAME))
    finally:
        await client.aclose()
        provider.shutdown()
        cache.close()
        ledger.close()
