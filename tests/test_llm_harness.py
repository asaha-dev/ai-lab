"""lab_llm: runner behaviour against a scripted fake model, plus the real client
against a mocked HTTP transport. No network."""

import asyncio
import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
from lab_llm import (
    Budget,
    ChatRequest,
    ChatResponse,
    ConfigError,
    ModelError,
    OpenAICompatibleClient,
    Outcome,
    Result,
    Runner,
    Task,
    parse_config,
)
from lab_llm import telemetry as t
from lab_llm.budget import CallRecord, SQLiteLedger
from lab_llm.cache import SQLiteCache
from lab_llm.config import HarnessConfig
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic import BaseModel


class Label(BaseModel):
    area: str
    relevant: bool


TASK: Task[str, Label] = Task(
    name="label",
    version="v1",
    system="Classify the text.",
    render=lambda text: f"Text: {text}",
    output=Label,
)
VALID = '{"area": "oncology", "relevant": true}'


class FakeClient:
    """Replies from a per-model script; a ModelError in the script is raised."""

    def __init__(self, script: dict[str, list[str | ModelError]]) -> None:
        self.script = {m: list(r) for m, r in script.items()}
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        reply = self.script[request.model].pop(0)
        if isinstance(reply, ModelError):
            raise reply
        return ChatResponse(reply, request.model, 100, 20, "stop", "r1")

    async def aclose(self) -> None:
        pass


def make_config(tmp_path: Path, **overrides: Any) -> HarnessConfig:
    raw: dict[str, Any] = {
        "project": "test",
        "state_dir": str(tmp_path),
        "endpoint": {"base_url": "http://127.0.0.1:4000/v1", "max_concurrency": 2},
        "models": {
            "small": {},
            "large": {},
            "paid": {"input_usd_per_mtok": 3.0, "output_usd_per_mtok": 15.0},
        },
        "tasks": {"label": {"models": ["small", "large"]}},
        "telemetry": {"exporter": "none"},
    }
    for key, value in overrides.items():
        raw[key] = value
    return parse_config(raw, env={})


class Harness:
    def __init__(
        self,
        config: HarnessConfig,
        client: FakeClient,
        clock: Any = None,
        now: datetime | None = None,
    ) -> None:
        self.exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.ledger = SQLiteLedger(config.state_dir / "ledger.sqlite")
        self.cache = SQLiteCache(config.state_dir / "cache.sqlite")
        fixed = now or datetime(2026, 12, 28, tzinfo=UTC)
        self.budget = Budget(
            config.budget, config.models, self.ledger, config.project, lambda: fixed
        )
        kwargs = {} if clock is None else {"clock": clock}
        self.runner = Runner(
            config,
            client,
            self.budget,
            self.cache,
            provider.get_tracer("test"),
            **kwargs,
        )

    def run(self, items: Sequence[tuple[str, str]]) -> list[Result[Label]]:
        return asyncio.run(self.runner.run(TASK, items))


def test_valid_output_is_returned_and_cached(tmp_path: Path) -> None:
    client = FakeClient({"small": [VALID]})
    h = Harness(make_config(tmp_path), client)
    [first] = h.run([("a", "text")])
    assert first.outcome is Outcome.OK
    assert first.output == Label(area="oncology", relevant=True)
    assert (first.model, first.calls, first.cached) == ("small", 1, False)
    [again] = h.run([("a", "text")])
    assert again.cached and again.calls == 0
    assert len(client.requests) == 1  # second run served from cache


def test_invalid_output_is_retried_with_the_validation_error(tmp_path: Path) -> None:
    client = FakeClient({"small": ['{"area": "oncology"}', VALID]})
    [result] = Harness(make_config(tmp_path), client).run([("a", "text")])
    assert result.outcome is Outcome.OK and result.calls == 2
    retry = client.requests[1].messages
    assert retry[-2] == {"role": "assistant", "content": '{"area": "oncology"}'}
    assert "relevant" in retry[-1]["content"]


def test_falls_back_to_the_next_model_then_abstains(tmp_path: Path) -> None:
    client = FakeClient({"small": ["no", "still no"], "large": [VALID]})
    [ok] = Harness(make_config(tmp_path), client).run([("a", "text")])
    assert (ok.outcome, ok.model, ok.calls) == (Outcome.OK, "large", 3)

    client = FakeClient({"small": ["no", "no"], "large": ["no", "no"]})
    [bad] = Harness(make_config(tmp_path / "2"), client).run([("a", "text")])
    assert bad.outcome is Outcome.ABSTAINED and bad.output is None
    assert bad.error is not None and "invalid output" in bad.error


def test_model_error_moves_to_the_next_model(tmp_path: Path) -> None:
    down = ModelError("connection refused", retryable=True, error_type="Conn")
    client = FakeClient({"small": [down], "large": [VALID]})
    [result] = Harness(make_config(tmp_path), client).run([("a", "text")])
    assert (result.outcome, result.model) == (Outcome.OK, "large")


def test_budget_stops_new_calls_and_reports_unattempted_items(tmp_path: Path) -> None:
    config = make_config(
        tmp_path,
        endpoint={"base_url": "http://x/v1", "max_concurrency": 1},
        budget={"max_calls": 2},
    )
    client = FakeClient({"small": [VALID, VALID, VALID]})
    h = Harness(config, client)
    results = h.run([("a", "one"), ("b", "two"), ("c", "three")])
    assert [r.outcome for r in results] == [
        Outcome.OK,
        Outcome.OK,
        Outcome.BUDGET_EXHAUSTED,
    ]
    assert h.budget.used().calls == 2  # ledger holds actual calls only


def test_budget_window_ignores_older_usage(tmp_path: Path) -> None:
    config = make_config(tmp_path, budget={"max_calls": 1, "window_days": 7})
    now = datetime(2026, 12, 28, tzinfo=UTC)
    h = Harness(config, FakeClient({"small": [VALID]}), now=now)
    h.ledger.record(
        CallRecord("test", "old", "label", "small", 1, 1, 0.0, now - timedelta(8))
    )
    [result] = h.run([("a", "text")])
    assert result.outcome is Outcome.OK


def test_paid_models_need_an_explicit_allowance(tmp_path: Path) -> None:
    tasks = {"label": {"models": ["paid"]}}
    with pytest.raises(ConfigError, match="max_cost_usd is 0"):
        Harness(make_config(tmp_path, tasks=tasks), FakeClient({})).run([("a", "x")])

    budget = {"max_cost_usd": 1.0, "allowed_models": ["paid"]}
    client = FakeClient({"paid": [VALID]})
    h = Harness(make_config(tmp_path / "2", tasks=tasks, budget=budget), client)
    [result] = h.run([("a", "x")])
    assert result.outcome is Outcome.OK
    assert h.budget.used().cost_usd == pytest.approx((100 * 3 + 20 * 15) / 1e6)


def test_run_deadline_stops_remaining_items(tmp_path: Path) -> None:
    config = make_config(
        tmp_path,
        endpoint={"base_url": "http://x/v1", "max_concurrency": 1},
        budget={"max_run_minutes": 1},
    )
    ticks = iter([0.0, 10.0, 120.0, 120.0])  # start, item a, item b, item c
    h = Harness(config, FakeClient({"small": [VALID]}), clock=lambda: next(ticks))
    results = h.run([("a", "x"), ("b", "y"), ("c", "z")])
    assert [r.outcome for r in results] == [
        Outcome.OK,
        Outcome.DEADLINE,
        Outcome.DEADLINE,
    ]


def test_spans_form_a_run_item_call_tree_with_genai_attributes(
    tmp_path: Path,
) -> None:
    client = FakeClient({"small": ["bad", VALID]})
    h = Harness(make_config(tmp_path), client)
    h.run([("a", "text")])
    spans = {s.name: s for s in h.exporter.get_finished_spans()}
    calls = [s for s in h.exporter.get_finished_spans() if s.name == "chat small"]
    run, item = spans["run label"], spans["item label"]
    assert item.parent is not None and item.parent.span_id == run.context.span_id
    assert all(c.parent and c.parent.span_id == item.context.span_id for c in calls)
    assert [c.attributes[t.VALIDATION] for c in calls] == ["invalid", "valid"]
    attrs = calls[1].attributes
    assert attrs[t.OPERATION] == "chat"
    assert attrs[t.REQUEST_MODEL] == "small"
    assert attrs[t.INPUT_TOKENS] == 100 and attrs[t.OUTPUT_TOKENS] == 20
    assert attrs[t.PROMPT_VERSION] == "v1"
    assert t.INPUT_MESSAGES not in attrs  # content capture is opt-in
    assert run.attributes["lab_llm.items.ok"] == 1


def test_agent_spans_nest_subagents(tmp_path: Path) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    with t.agent_span(tracer, "planner"), t.agent_span(tracer, "searcher", "s-1"):
        pass
    spans = {s.name: s for s in exporter.get_finished_spans()}
    child, parent = spans["invoke_agent searcher"], spans["invoke_agent planner"]
    assert child.parent is not None
    assert child.parent.span_id == parent.context.span_id
    assert child.attributes[t.AGENT_ID] == "s-1"


def test_config_validation_and_environment(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="undeclared models: ghost"):
        make_config(tmp_path, tasks={"label": {"models": ["ghost"]}})
    raw = {
        "project": "p",
        "state_dir": "${DATA}/state",
        "endpoint": {"base_url": "http://local/v1"},
        "models": {"m": {}},
        "tasks": {},
    }
    with pytest.raises(ConfigError, match="DATA is not set"):
        parse_config(raw, env={})
    config = parse_config(raw, env={"DATA": "/d", "LAB_LLM_BASE_URL": "http://gpu/v1"})
    assert config.state_dir == Path("/d/state")
    assert config.endpoint.base_url == "http://gpu/v1"


def _client(handler: Any) -> OpenAICompatibleClient:
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    sdk = openai.AsyncOpenAI(
        base_url="http://test/v1", api_key="k", max_retries=0, http_client=http
    )
    return OpenAICompatibleClient(
        "http://test/v1", "k", timeout_seconds=5, max_retries=0, client=sdk
    )


REQUEST = ChatRequest(
    "m",
    [{"role": "user", "content": "hi"}],
    50,
    0.0,
    "Label",
    Label.model_json_schema(),
)


def test_openai_compatible_client_parses_and_sends_the_schema() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": "m-1",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": VALID},
                    }
                ],
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "total_tokens": 10,
                },
            },
        )

    response = asyncio.run(_client(handler).complete(REQUEST))
    assert (response.text, response.model) == (VALID, "m-1")
    assert (response.input_tokens, response.output_tokens) == (7, 3)
    assert sent[0]["response_format"]["type"] == "json_schema"
    assert sent[0]["response_format"]["json_schema"]["name"] == "Label"


@pytest.mark.parametrize(
    ("status", "retryable"), [(503, True), (429, True), (400, False), (404, False)]
)
def test_openai_compatible_client_classifies_errors(
    status: int, retryable: bool
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json={"error": {"message": "x"}})

    with pytest.raises(ModelError) as info:
        asyncio.run(_client(handler).complete(REQUEST))
    assert info.value.retryable is retryable
