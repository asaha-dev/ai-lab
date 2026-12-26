"""OpenTelemetry tracing that follows the GenAI semantic conventions.

Spans nest into an execution graph: a run contains one span per item, which
contains one inference span per model call and one execute_tool span per tool
call. Agents and subagents use
`agent_span`, so a subagent's work appears as a child of the agent that
called it. Any OTLP receiver can display the tree (MLflow, Jaeger, Phoenix, a
cloud trace service).

The GenAI conventions are at "Development" stability
(github.com/open-telemetry/semantic-conventions-genai), so every attribute name
is defined here and nowhere else.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from .config import TelemetryConfig

# GenAI semantic conventions (Development).
OPERATION = "gen_ai.operation.name"
PROVIDER = "gen_ai.provider.name"
REQUEST_MODEL = "gen_ai.request.model"
REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
REQUEST_TEMPERATURE = "gen_ai.request.temperature"
RESPONSE_MODEL = "gen_ai.response.model"
RESPONSE_ID = "gen_ai.response.id"
RESPONSE_CACHED = "gen_ai.response.cached"
FINISH_REASONS = "gen_ai.response.finish_reasons"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
PROMPT_NAME = "gen_ai.prompt.name"
PROMPT_VERSION = "gen_ai.prompt.version"
OUTPUT_TYPE = "gen_ai.output.type"
AGENT_NAME = "gen_ai.agent.name"
AGENT_ID = "gen_ai.agent.id"
TOOL_NAME = "gen_ai.tool.name"
TOOL_CALL_ID = "gen_ai.tool.call.id"
TOOL_TYPE = "gen_ai.tool.type"
TOOL_DESCRIPTION = "gen_ai.tool.description"
TOOL_ARGUMENTS = "gen_ai.tool.call.arguments"  # opt-in content
TOOL_RESULT = "gen_ai.tool.call.result"  # opt-in content
SYSTEM_INSTRUCTIONS = "gen_ai.system_instructions"  # opt-in content
INPUT_MESSAGES = "gen_ai.input.messages"  # opt-in content
OUTPUT_MESSAGES = "gen_ai.output.messages"  # opt-in content
# Stable OpenTelemetry attributes.
ERROR_TYPE = "error.type"
SERVER_ADDRESS = "server.address"
SERVER_PORT = "server.port"
# This harness's own attributes.
RUN_ID = "lab_llm.run.id"
PROJECT = "lab_llm.project"
ITEM_ID = "lab_llm.item.id"
ATTEMPT = "lab_llm.attempt"
VALIDATION = "lab_llm.validation"  # valid | invalid
OUTCOME = "lab_llm.outcome"
COST_USD = "lab_llm.cost_usd"

TRACER_NAME = "lab_llm"


def inference_span_name(model: str) -> str:
    return f"chat {model}"


@contextmanager
def agent_span(
    tracer: trace.Tracer, name: str, agent_id: str | None = None
) -> Iterator[trace.Span]:
    """Wrap an agent's (or subagent's) work so it nests in the execution graph."""
    with tracer.start_as_current_span(f"invoke_agent {name}") as span:
        span.set_attribute(OPERATION, "invoke_agent")
        span.set_attribute(AGENT_NAME, name)
        if agent_id:
            span.set_attribute(AGENT_ID, agent_id)
        yield span


class JsonlSpanExporter(SpanExporter):
    """Appends finished spans as JSON lines, so traces exist without a server."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = [json.dumps(json.loads(s.to_json())) for s in spans]
        try:
            with self._lock, self._path.open("a", encoding="utf-8") as f:
                f.write("".join(line + "\n" for line in lines))
        except OSError:
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def tracer_provider(
    config: TelemetryConfig, state_dir: Path, service_name: str
) -> TracerProvider:
    """Build a provider for one harness. It is not installed globally; pass
    `provider.get_tracer(...)` to the runner and call `shutdown()` at the end."""
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if config.exporter == "jsonl":
        exporter: SpanExporter = JsonlSpanExporter(state_dir / "traces.jsonl")
        provider.add_span_processor(BatchSpanProcessor(exporter))
    elif config.exporter == "otlp":
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
        except ImportError as e:
            raise RuntimeError(
                "telemetry.exporter is otlp: install lab-llm[otlp]"
            ) from e
        # Endpoint and headers come from the standard OTEL_EXPORTER_OTLP_* variables.
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    return provider
