"""Run a task over many items: cache, budget, validate, retry, fall back, trace.

For each item the runner tries the task's models in order. For each model it
checks the cache, reserves budget and calls the endpoint. Output that fails the
schema is retried once with the validation error, then the next model is tried.
If no model produces valid output the item is abstained: a missing label is
safer than a guessed one. Running out of budget or time stops new calls; items
not attempted are reported as such rather than silently dropped.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from urllib.parse import urlsplit

from opentelemetry import trace
from pydantic import BaseModel, ValidationError

from . import telemetry as t
from .budget import Budget, BudgetExceeded, ModelNotAllowed
from .cache import Cache
from .client import ChatRequest, ChatResponse, ModelClient, ModelError, ToolCall
from .config import ConfigError, HarnessConfig, TaskConfig
from .task import Task
from .tools import Tool, ToolError, resolve_tools


class Outcome(StrEnum):
    OK = "ok"
    ABSTAINED = "abstained"  # no model produced valid output
    BUDGET_EXHAUSTED = "budget_exhausted"  # not attempted: budget spent
    DEADLINE = "deadline"  # not attempted: run time limit reached


@dataclass(frozen=True)
class Result[Out: BaseModel]:
    item_id: str
    outcome: Outcome
    output: Out | None = None
    model: str | None = None
    calls: int = 0
    cached: bool = False
    error: str | None = None


def _estimate_tokens(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> int:
    # About four characters per token for English; reservations only need to
    # be roughly right, and the ledger records the actual counts.
    chars = sum(len(str(m.get("content") or "")) for m in messages)
    chars += sum(
        len(json.dumps(m["tool_calls"])) for m in messages if "tool_calls" in m
    )
    chars += len(json.dumps(tools)) if tools else 0
    return chars // 4 + 8 * len(messages)


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


class _Stop(Exception):
    def __init__(self, outcome: Outcome, reason: str) -> None:
        super().__init__(reason)
        self.outcome = outcome


class Runner:
    def __init__(
        self,
        config: HarnessConfig,
        client: ModelClient,
        budget: Budget,
        cache: Cache,
        tracer: trace.Tracer,
        clock: Callable[[], float] = time.monotonic,
        tools: Mapping[str, Tool] | None = None,
    ) -> None:
        self.config = config
        self._tools = dict(tools or {})  # registry: plugin, project and MCP tools
        self._client = client
        self._budget = budget
        self._cache = cache
        self._tracer = tracer
        self._clock = clock
        url = urlsplit(config.endpoint.base_url)
        self._server = (url.hostname or "", url.port)

    @property
    def tracer(self) -> trace.Tracer:
        """The run's tracer, so callers can nest agent spans around runs."""
        return self._tracer

    async def run[In, Out: BaseModel](
        self, task: Task[In, Out], items: Sequence[tuple[str, In]]
    ) -> list[Result[Out]]:
        """Process `(item_id, item)` pairs; results come back in input order."""
        if task.name not in self.config.tasks:
            raise ConfigError(f"task {task.name!r} is not in the configuration")
        task_config = self.config.tasks[task.name]
        models = self._allowed_models(task_config)
        tools = resolve_tools(
            task_config.tools,
            task.tools,
            self._tools,
            allow_write=self.config.budget.allow_write_tools,
        )
        run_id = uuid.uuid4().hex
        minutes = self.config.budget.max_run_minutes
        deadline = None if minutes is None else self._clock() + minutes * 60
        stop: list[_Stop] = []  # first stop reason, shared across items
        limit = asyncio.Semaphore(self.config.endpoint.max_concurrency)

        async def one(item_id: str, item: In) -> Result[Out]:
            async with limit:
                if not stop and deadline is not None and self._clock() >= deadline:
                    stop.append(_Stop(Outcome.DEADLINE, "max_run_minutes reached"))
                if stop:
                    return Result(item_id, stop[0].outcome, error=str(stop[0]))
                try:
                    return await self._item(
                        task, task_config, models, tools, run_id, item_id, item
                    )
                except _Stop as s:
                    if not stop:
                        stop.append(s)
                    return Result(item_id, s.outcome, error=str(s))

        with self._tracer.start_as_current_span(f"run {task.name}") as span:
            span.set_attribute(t.RUN_ID, run_id)
            span.set_attribute(t.PROJECT, self.config.project)
            span.set_attribute(t.PROMPT_NAME, task.name)
            span.set_attribute(t.PROMPT_VERSION, task.version)
            results = await asyncio.gather(*(one(i, x) for i, x in items))
            for outcome in Outcome:
                n = sum(r.outcome is outcome for r in results)
                span.set_attribute(f"lab_llm.items.{outcome.value}", n)
        return list(results)

    def _allowed_models(self, task_config: TaskConfig) -> list[str]:
        allowed, refused = [], []
        for model in task_config.models:
            try:
                self._budget.check_model(model)
                allowed.append(model)
            except ModelNotAllowed as e:
                refused.append(str(e))
        if not allowed:
            raise ConfigError(
                "no model is allowed by the budget: " + "; ".join(refused)
            )
        return allowed

    async def _item[In, Out: BaseModel](
        self,
        task: Task[In, Out],
        task_config: TaskConfig,
        models: list[str],
        tools: dict[str, Tool],
        run_id: str,
        item_id: str,
        item: In,
    ) -> Result[Out]:
        with self._tracer.start_as_current_span(f"item {task.name}") as span:
            span.set_attribute(t.ITEM_ID, item_id)
            specs = [tool.spec() for tool in tools.values()] or None
            calls, error = 0, "no attempt"
            for model in models:
                key = task.cache_key(model, item, list(tools))
                if task_config.cache and (hit := self._cache.get(key)) is not None:
                    span.set_attribute(t.RESPONSE_CACHED, True)
                    span.set_attribute(t.OUTCOME, Outcome.OK.value)
                    cached = task.output.model_validate_json(hit)
                    return Result(item_id, Outcome.OK, cached, model, 0, cached=True)
                messages: list[dict[str, Any]] = list(task.messages(item))
                retries_left = task_config.attempts_per_model - 1
                tool_calls_left = task_config.max_tool_calls
                for step in range(1, task_config.max_steps + 1):
                    calls += 1
                    try:
                        response, output, invalid = await self._call(
                            task, task_config, model, messages, specs, run_id, step
                        )
                    except ModelError as e:
                        error = f"{model}: {e.error_type}: {e}"
                        break  # transport retries already happened; next model
                    if response.tool_calls:
                        messages.append(_assistant_tool_message(response))
                        for call in response.tool_calls:
                            if tool_calls_left > 0:
                                tool_calls_left -= 1
                                content = await self._run_tool(tools, call, task_config)
                            else:
                                content = "error: tool call limit reached; answer now"
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.id,
                                    "content": content,
                                }
                            )
                        error = f"{model}: max_steps reached during tool use"
                        continue
                    if invalid is not None:
                        error = (
                            f"{model}: invalid output: {invalid.error_count()} errors"
                        )
                        if retries_left == 0:
                            break
                        retries_left -= 1
                        messages = [
                            *messages,
                            {"role": "assistant", "content": response.text},
                            {
                                "role": "user",
                                "content": "That reply did not match the required "
                                f"JSON schema:\n{_short(invalid)}\n"
                                "Reply again with JSON only.",
                            },
                        ]
                        continue
                    assert output is not None
                    if task_config.cache:
                        self._cache.put(
                            key,
                            task=task.name,
                            version=task.version,
                            model=model,
                            value=output.model_dump_json(),
                        )
                    span.set_attribute(t.OUTCOME, Outcome.OK.value)
                    return Result(item_id, Outcome.OK, output, model, calls)
            span.set_attribute(t.OUTCOME, Outcome.ABSTAINED.value)
            return Result(item_id, Outcome.ABSTAINED, calls=calls, error=error)

    async def _run_tool(
        self, tools: dict[str, Tool], call: ToolCall, task_config: TaskConfig
    ) -> str:
        """Run one tool call. Failures become text the model can read and act on."""
        with self._tracer.start_as_current_span(f"execute_tool {call.name}") as span:
            span.set_attribute(t.OPERATION, "execute_tool")
            span.set_attribute(t.TOOL_NAME, call.name)
            span.set_attribute(t.TOOL_CALL_ID, call.id)
            capture = self.config.telemetry.capture_content
            if capture:
                span.set_attribute(t.TOOL_ARGUMENTS, call.arguments)
            tool = tools.get(call.name)
            if tool is None:
                return _tool_failure(span, "unknown_tool", f"no tool named {call.name}")
            span.set_attribute(t.TOOL_TYPE, tool.kind)
            span.set_attribute(t.TOOL_DESCRIPTION, tool.description)
            try:
                arguments = json.loads(call.arguments or "{}")
                if not isinstance(arguments, dict):
                    raise ValueError("arguments must be a JSON object")
            except ValueError as e:
                return _tool_failure(span, "invalid_arguments", str(e))
            try:
                result = await asyncio.wait_for(
                    tool.call(arguments), task_config.tool_timeout_seconds
                )
            except TimeoutError:
                return _tool_failure(span, "timeout", "the tool timed out")
            except ToolError as e:
                return _tool_failure(span, "tool_error", str(e))
            except Exception as e:
                # Tools are plugin or third-party code; one failing tool must
                # not end the run. The failure is traced and shown to the model.
                return _tool_failure(span, type(e).__name__, f"tool failed: {e}")
            limit = task_config.tool_result_max_chars
            if len(result) > limit:
                result = result[:limit] + f"\n[truncated at {limit} characters]"
            if capture:
                span.set_attribute(t.TOOL_RESULT, result)
            return result

    async def _call[In, Out: BaseModel](
        self,
        task: Task[In, Out],
        task_config: TaskConfig,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        run_id: str,
        attempt: int,
    ) -> tuple[ChatResponse, Out | None, ValidationError | None]:
        """One model call, validated inside its span so the trace shows which
        call produced invalid output."""
        try:
            reservation = await self._budget.reserve(
                model, _estimate_tokens(messages, tools), task_config.max_output_tokens
            )
        except BudgetExceeded as e:
            raise _Stop(Outcome.BUDGET_EXHAUSTED, str(e)) from e
        request = ChatRequest(
            model=model,
            messages=messages,
            max_tokens=task_config.max_output_tokens,
            temperature=task_config.temperature,
            schema_name=task.output.__name__,
            json_schema=task.json_schema(),
            tools=tools,
        )
        with self._tracer.start_as_current_span(
            t.inference_span_name(model), kind=trace.SpanKind.CLIENT
        ) as span:
            self._request_attributes(
                span, task.name, task.version, task.system, request, attempt
            )
            try:
                response = await self._client.complete(request)
            except ModelError as e:
                self._budget.release(reservation)
                span.set_attribute(t.ERROR_TYPE, e.error_type)
                span.set_status(trace.StatusCode.ERROR, str(e))
                raise
            cost = self._budget.settle(
                reservation,
                run_id=run_id,
                task=task.name,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
            )
            self._response_attributes(span, response, cost)
            if response.tool_calls:
                span.set_attribute(t.VALIDATION, "tool_calls")
                return response, None, None
            try:
                output = task.output.model_validate_json(_strip_fences(response.text))
            except ValidationError as e:
                span.set_attribute(t.VALIDATION, "invalid")
                return response, None, e
            span.set_attribute(t.VALIDATION, "valid")
            return response, output, None

    def _request_attributes(
        self,
        span: trace.Span,
        task_name: str,
        version: str,
        system: str,
        request: ChatRequest,
        attempt: int,
    ) -> None:
        span.set_attribute(t.OPERATION, "chat")
        span.set_attribute(t.PROVIDER, self.config.models[request.model].provider)
        span.set_attribute(t.REQUEST_MODEL, request.model)
        span.set_attribute(t.REQUEST_MAX_TOKENS, request.max_tokens)
        span.set_attribute(t.REQUEST_TEMPERATURE, request.temperature)
        span.set_attribute(t.PROMPT_NAME, task_name)
        span.set_attribute(t.PROMPT_VERSION, version)
        span.set_attribute(t.OUTPUT_TYPE, "json")
        span.set_attribute(t.ATTEMPT, attempt)
        host, port = self._server
        span.set_attribute(t.SERVER_ADDRESS, host)
        if port is not None:
            span.set_attribute(t.SERVER_PORT, port)
        if self.config.telemetry.capture_content:
            span.set_attribute(t.SYSTEM_INSTRUCTIONS, system)
            span.set_attribute(t.INPUT_MESSAGES, json.dumps(request.messages))

    def _response_attributes(
        self, span: trace.Span, response: ChatResponse, cost: float
    ) -> None:
        span.set_attribute(t.RESPONSE_MODEL, response.model)
        if response.response_id:
            span.set_attribute(t.RESPONSE_ID, response.response_id)
        if response.finish_reason:
            span.set_attribute(t.FINISH_REASONS, [response.finish_reason])
        span.set_attribute(t.INPUT_TOKENS, response.input_tokens)
        span.set_attribute(t.OUTPUT_TOKENS, response.output_tokens)
        span.set_attribute(t.COST_USD, cost)
        if self.config.telemetry.capture_content:
            span.set_attribute(
                t.OUTPUT_MESSAGES,
                json.dumps([{"role": "assistant", "content": response.text}]),
            )


def _short(error: ValidationError, limit: int = 5) -> str:
    lines = [
        f"- {'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}"
        for e in error.errors()[:limit]
    ]
    return "\n".join(lines)


def _assistant_tool_message(response: ChatResponse) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": response.text or None,
        "tool_calls": [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments},
            }
            for c in response.tool_calls
        ],
    }


def _tool_failure(span: trace.Span, error_type: str, message: str) -> str:
    span.set_attribute(t.ERROR_TYPE, error_type)
    span.set_status(trace.StatusCode.ERROR, message)
    return f"error: {message}"
