"""lab_llm tool calling, MCP tools and plugins: scripted fake model, an
in-process MCP server and a mocked HTTP transport. No network."""

import asyncio
import json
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
    OpenAICompatibleClient,
    Outcome,
    Runner,
    Task,
    Tool,
    ToolCall,
    ToolError,
    function_tool,
    parse_config,
)
from lab_llm import telemetry as t
from lab_llm import tools as tools_module
from lab_llm.budget import SQLiteLedger
from lab_llm.cache import SQLiteCache
from lab_llm.config import HarnessConfig
from lab_llm.mcp_tools import tools_from_client
from mcp import Client
from mcp.server.mcpserver import MCPServer
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic import BaseModel


class Stage(BaseModel):
    nct_id: str
    phase: str


class StageArgs(BaseModel):
    nct_id: str


def lookup(args: StageArgs) -> dict[str, str]:
    return {"nct_id": args.nct_id, "phase": "PHASE2"}


LOOKUP = function_tool("trial_stage", "Look up a trial's phase.", StageArgs, lookup)
TASK: Task[str, Stage] = Task(
    name="stage",
    version="v1",
    system="Find the trial phase using the tools, then answer in JSON.",
    render=lambda nct: f"Trial: {nct}",
    output=Stage,
    tools=(LOOKUP,),
)
FINAL = '{"nct_id": "NCT1", "phase": "PHASE2"}'


def call(name: str, arguments: str, call_id: str = "c1") -> ToolCall:
    return ToolCall(call_id, name, arguments)


class FakeClient:
    """Replies from a script; a tuple of ToolCalls asks for tools."""

    def __init__(self, script: list[str | tuple[ToolCall, ...]]) -> None:
        self.script = list(script)
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        reply = self.script.pop(0)
        if isinstance(reply, tuple):
            return ChatResponse("", request.model, 50, 10, "tool_calls", "r", reply)
        return ChatResponse(reply, request.model, 50, 10, "stop", "r")

    async def aclose(self) -> None:
        pass


def make_config(tmp_path: Path, **task: Any) -> HarnessConfig:
    return parse_config(
        {
            "project": "tools",
            "state_dir": str(tmp_path),
            "endpoint": {"base_url": "http://127.0.0.1:4000/v1"},
            "models": {"m": {}},
            "tasks": {"stage": {"models": ["m"], **task}},
            "telemetry": {"exporter": "none"},
        },
        env={},
    )


def make_runner(
    config: HarnessConfig, client: FakeClient, registry: dict[str, Tool] | None = None
) -> tuple[Runner, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    ledger = SQLiteLedger(config.state_dir / "ledger.sqlite")
    budget = Budget(config.budget, config.models, ledger, config.project)
    runner = Runner(
        config,
        client,
        budget,
        SQLiteCache(config.state_dir / "cache.sqlite"),
        provider.get_tracer("test"),
        tools=registry,
    )
    return runner, exporter


def run(runner: Runner, task: Task[str, Stage] = TASK) -> Any:
    [result] = asyncio.run(runner.run(task, [("a", "NCT1")]))
    return result


def test_tool_call_result_goes_back_to_the_model(tmp_path: Path) -> None:
    client = FakeClient([(call("trial_stage", '{"nct_id": "NCT1"}'),), FINAL])
    runner, exporter = make_runner(make_config(tmp_path), client)
    result = run(runner)
    assert result.outcome is Outcome.OK and result.output.phase == "PHASE2"
    assert client.requests[0].tools is not None
    assert client.requests[0].tools[0]["function"]["name"] == "trial_stage"
    second = client.requests[1].messages
    assert second[-2]["tool_calls"][0]["function"]["name"] == "trial_stage"
    assert second[-1] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": '{"nct_id": "NCT1", "phase": "PHASE2"}',
    }
    spans = {s.name: s for s in exporter.get_finished_spans()}
    tool_span, item = spans["execute_tool trial_stage"], spans["item stage"]
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == item.context.span_id
    assert tool_span.attributes[t.OPERATION] == "execute_tool"
    assert tool_span.attributes[t.TOOL_CALL_ID] == "c1"
    assert t.TOOL_ARGUMENTS not in tool_span.attributes  # content is opt-in


@pytest.mark.parametrize(
    ("tool_call", "expected"),
    [
        (call("nope", "{}"), "error: no tool named nope"),
        (call("trial_stage", "not json"), "error: Expecting value"),
        (call("trial_stage", "{}"), "error: invalid arguments"),
    ],
)
def test_tool_failures_are_shown_to_the_model(
    tmp_path: Path, tool_call: ToolCall, expected: str
) -> None:
    client = FakeClient([(tool_call,), FINAL])
    result = run(make_runner(make_config(tmp_path), client)[0])
    assert result.outcome is Outcome.OK
    assert client.requests[1].messages[-1]["content"].startswith(expected)


def test_a_crashing_tool_does_not_end_the_run(tmp_path: Path) -> None:
    async def boom(arguments: dict[str, Any]) -> str:
        raise RuntimeError("database down")

    broken = Tool("trial_stage", "Look up a trial.", {"type": "object"}, boom)
    task = Task("stage", "v1", "s", lambda x: x, Stage, tools=(broken,))
    client = FakeClient([(call("trial_stage", "{}"),), FINAL])
    runner, exporter = make_runner(make_config(tmp_path), client)
    assert run(runner, task).outcome is Outcome.OK
    assert "database down" in client.requests[1].messages[-1]["content"]
    [span] = [s for s in exporter.get_finished_spans() if s.name.startswith("execute")]
    assert span.attributes[t.ERROR_TYPE] == "RuntimeError"


def test_step_and_tool_call_limits(tmp_path: Path) -> None:
    loop = (call("trial_stage", '{"nct_id": "NCT1"}'),)
    client = FakeClient([loop, loop, loop])
    result = run(make_runner(make_config(tmp_path, max_steps=3), client)[0])
    assert result.outcome is Outcome.ABSTAINED
    assert result.error is not None and "max_steps" in result.error

    client = FakeClient([loop, loop, FINAL])
    config = make_config(tmp_path / "2", max_tool_calls=1)
    assert run(make_runner(config, client)[0]).outcome is Outcome.OK
    assert "limit reached" in client.requests[2].messages[-1]["content"]


def test_write_tools_need_an_explicit_allowance(tmp_path: Path) -> None:
    writer = function_tool("save", "Save.", StageArgs, lookup, read_only=False)
    task = Task("stage", "v1", "s", lambda x: x, Stage, tools=(writer,))
    runner, _ = make_runner(make_config(tmp_path), FakeClient([FINAL]))
    with pytest.raises(ConfigError, match="allow_write_tools"):
        run(runner, task)


def test_registry_tools_are_offered_only_when_the_task_names_them(
    tmp_path: Path,
) -> None:
    plain = Task("stage", "v1", "s", lambda x: x, Stage)
    registry = {"trial_stage": LOOKUP}
    client = FakeClient([FINAL])
    run(make_runner(make_config(tmp_path), client, registry)[0], plain)
    assert client.requests[0].tools is None

    client = FakeClient([FINAL])
    config = make_config(tmp_path / "2", tools=["trial_stage"])
    run(make_runner(config, client, registry)[0], plain)
    assert client.requests[0].tools is not None

    with pytest.raises(ConfigError, match="not available"):
        run(make_runner(config, FakeClient([FINAL]), {})[0], plain)


def test_mcp_tools_through_an_in_process_server(tmp_path: Path) -> None:
    server = MCPServer("trials")

    @server.tool()
    def trial_stage(nct_id: str) -> str:
        """Look up a trial's phase."""
        return json.dumps({"nct_id": nct_id, "phase": "PHASE3"})

    @server.tool()
    def delete_trial(nct_id: str) -> str:
        """Not allowlisted."""
        raise AssertionError("never offered")

    config = parse_config(
        {
            "project": "tools",
            "state_dir": str(tmp_path),
            "endpoint": {"base_url": "http://x/v1"},
            "models": {"m": {}},
            "mcp_servers": {"trials": {"command": "unused", "tools": ["trial_stage"]}},
            "tasks": {"stage": {"models": ["m"], "tools": ["trials.trial_stage"]}},
            "telemetry": {"exporter": "none"},
        },
        env={},
    )

    async def scenario() -> Any:
        async with Client(server) as client:
            mcp = await tools_from_client(
                "trials", client, config.mcp_servers["trials"], ["trial_stage"]
            )
            assert list(mcp) == ["trials.trial_stage"]
            tool = mcp["trials.trial_stage"]
            assert (tool.name, tool.kind, tool.read_only) == (
                "trials__trial_stage",
                "extension",
                True,
            )
            fake = FakeClient(
                [(call("trials__trial_stage", '{"nct_id": "NCT9"}'),), FINAL]
            )
            runner, _ = make_runner(config, fake, mcp)
            plain = Task("stage", "v1", "s", lambda x: x, Stage)
            [result] = await runner.run(plain, [("a", "NCT9")])
            return result, fake

    result, fake = asyncio.run(scenario())
    assert result.outcome is Outcome.OK
    assert "PHASE3" in fake.requests[1].messages[-1]["content"]


def test_mcp_config_requires_allowlisted_tools(tmp_path: Path) -> None:
    raw: dict[str, Any] = {
        "project": "p",
        "state_dir": str(tmp_path),
        "endpoint": {"base_url": "http://x/v1"},
        "models": {"m": {}},
        "mcp_servers": {"trials": {"url": "http://mcp/", "tools": ["trial_stage"]}},
        "tasks": {"stage": {"models": ["m"], "tools": ["trials.delete_trial"]}},
    }
    with pytest.raises(ConfigError, match="allowlist"):
        parse_config(raw, env={})
    raw["mcp_servers"]["trials"]["command"] = "also"
    with pytest.raises(ConfigError, match="exactly one of command or url"):
        parse_config(raw, env={})


def test_plugins_load_from_entry_points(monkeypatch: pytest.MonkeyPatch) -> None:
    class EntryPoint:
        name = "org-tools"

        def load(self) -> Any:
            return lambda: [LOOKUP]

    monkeypatch.setattr(tools_module, "entry_points", lambda group: [EntryPoint()])
    assert list(tools_module.load_plugin_tools(["org-tools"])) == ["trial_stage"]
    with pytest.raises(ConfigError, match="not found"):
        tools_module.load_plugin_tools(["missing"])


def test_function_tool_validates_arguments() -> None:
    assert json.loads(asyncio.run(LOOKUP.call({"nct_id": "N"})))["phase"] == "PHASE2"
    with pytest.raises(ToolError, match="invalid arguments"):
        asyncio.run(LOOKUP.call({}))
    with pytest.raises(ValueError, match="must match"):
        Tool("bad name", "d", {}, LOOKUP.call)


def test_client_sends_tools_and_parses_tool_calls() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "trial_stage", "arguments": '{"nct_id":"N"}'},
                }
            ],
        }
        return httpx2.Response(
            200,
            json={
                "id": "c",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {"index": 0, "finish_reason": "tool_calls", "message": message}
                ],
            },
        )

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    sdk = openai.AsyncOpenAI(
        base_url="http://t/v1", api_key="k", max_retries=0, http_client=http
    )
    client = OpenAICompatibleClient(
        "http://t/v1", "k", timeout_seconds=5, max_retries=0, client=sdk
    )
    request = ChatRequest(
        "m",
        [{"role": "user", "content": "x"}],
        50,
        0.0,
        "Stage",
        Stage.model_json_schema(),
        tools=[LOOKUP.spec()],
    )
    response = asyncio.run(client.complete(request))
    assert response.tool_calls == (ToolCall("call_1", "trial_stage", '{"nct_id":"N"}'),)
    assert sent[0]["tools"][0]["function"]["name"] == "trial_stage"
