"""Model access through one interface: the OpenAI-compatible chat completions API.

LiteLLM, Ollama, vLLM, SGLang and most hosted providers serve this API, so the
harness stays model-agnostic: which model or machine answers is configuration.
"""

from __future__ import annotations

import ssl
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import httpx2
import openai
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.shared_params import ResponseFormatJSONSchema


@dataclass(frozen=True)
class ChatRequest:
    model: str
    messages: list[dict[str, Any]]  # role/content, plus tool calls and results
    max_tokens: int
    temperature: float
    schema_name: str
    json_schema: dict[str, Any]  # JSON Schema of the expected final output
    tools: list[dict[str, Any]] | None = None  # OpenAI-compatible tool specs


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text as the model produced it; may be invalid


@dataclass(frozen=True)
class ChatResponse:
    text: str
    model: str  # as reported by the endpoint
    input_tokens: int
    output_tokens: int
    finish_reason: str | None
    response_id: str | None
    tool_calls: tuple[ToolCall, ...] = ()


class ModelError(Exception):
    """A call failed. `retryable` separates outages from permanent errors."""

    def __init__(self, message: str, *, retryable: bool, error_type: str) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.error_type = error_type


class ModelClient(Protocol):
    async def complete(self, request: ChatRequest) -> ChatResponse: ...

    async def aclose(self) -> None: ...


_RETRYABLE = (
    openai.APIConnectionError,  # includes timeouts
    openai.RateLimitError,
    openai.InternalServerError,
)


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        *,
        timeout_seconds: float,
        max_retries: int,
        headers: Mapping[str, str] | None = None,
        ca_bundle: Path | None = None,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        http = None
        if ca_bundle is not None:
            http = httpx2.AsyncClient(
                verify=ssl.create_default_context(cafile=str(ca_bundle)),
                timeout=timeout_seconds,
            )
        # Local endpoints ignore the key, but the SDK requires a value.
        self._client = client or openai.AsyncOpenAI(
            base_url=base_url,
            api_key=api_key or "unused",
            timeout=timeout_seconds,
            max_retries=max_retries,
            default_headers=dict(headers or {}),
            http_client=http,
        )

    async def complete(self, request: ChatRequest) -> ChatResponse:
        try:
            response = await self._client.chat.completions.create(
                model=request.model,
                # Plain role/content dicts are what the SDK's TypedDicts describe.
                messages=cast(list[ChatCompletionMessageParam], request.messages),
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                response_format=ResponseFormatJSONSchema(
                    type="json_schema",
                    json_schema={
                        "name": request.schema_name,
                        "schema": request.json_schema,
                    },
                ),
                **self._tool_args(request),
            )
        except _RETRYABLE as e:
            raise ModelError(str(e), retryable=True, error_type=type(e).__name__) from e
        except openai.OpenAIError as e:
            raise ModelError(
                str(e), retryable=False, error_type=type(e).__name__
            ) from e
        if not response.choices:
            raise ModelError(
                "response had no choices", retryable=False, error_type="EmptyResponse"
            )
        choice = response.choices[0]
        usage = response.usage
        calls = tuple(
            ToolCall(c.id, c.function.name, c.function.arguments)
            for c in choice.message.tool_calls or ()
            if c.type == "function"
        )
        return ChatResponse(
            text=choice.message.content or "",
            model=response.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason,
            response_id=response.id,
            tool_calls=calls,
        )

    @staticmethod
    def _tool_args(request: ChatRequest) -> dict[str, Any]:
        if not request.tools:
            return {}
        return {"tools": cast(list[ChatCompletionToolParam], request.tools)}

    async def aclose(self) -> None:
        await self._client.close()
