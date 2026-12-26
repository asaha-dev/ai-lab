"""Tools a model may call: Python functions, plugin tools and MCP tools.

Every tool has the same shape, so the runner treats them alike: a name, a
description, a JSON Schema for its arguments and an async function that returns
text for the model. Tools are read-only unless declared otherwise, and the
budget refuses write tools unless `budget.allow_write_tools` is set.

Organisation-specific tools live in a separate package that exposes a function
in the "lab_llm.tools" entry-point group; a project loads it by listing the
entry point's name under `plugins`. This package never needs editing for that.
"""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any

from pydantic import BaseModel, ValidationError

from .config import ConfigError

ENTRY_POINT_GROUP = "lab_llm.tools"
_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")  # what OpenAI-compatible APIs accept


class ToolError(Exception):
    """A tool could not produce a result; the message is returned to the model."""


@dataclass(frozen=True)
class Tool:
    name: str  # as the model sees it
    description: str
    parameters: dict[str, Any]  # JSON Schema of the arguments
    call: Callable[[dict[str, Any]], Awaitable[str]]
    read_only: bool = True
    kind: str = "function"  # gen_ai.tool.type: "function", or "extension" for MCP

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            raise ValueError(f"tool name {self.name!r} must match {_NAME.pattern}")

    def spec(self) -> dict[str, Any]:
        """The tool in the OpenAI-compatible `tools` request format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def as_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    return json.dumps(value, ensure_ascii=False, default=str)


def function_tool[A: BaseModel](
    name: str,
    description: str,
    args: type[A],
    fn: Callable[[A], object],
    *,
    read_only: bool = True,
) -> Tool:
    """Wrap a Python function whose arguments are a Pydantic model.

    Arguments are validated before the function runs; invalid arguments become
    a ToolError the model can read and correct. `fn` may be sync or async and
    may return text, a Pydantic model or anything JSON-serialisable.
    """

    async def call(raw: dict[str, Any]) -> str:
        try:
            parsed = args.model_validate(raw)
        except ValidationError as e:
            raise ToolError(f"invalid arguments: {e.error_count()} errors: {e}") from e
        result = fn(parsed)
        if inspect.isawaitable(result):
            result = await result
        return as_text(result)

    return Tool(name, description, args.model_json_schema(), call, read_only)


def load_plugin_tools(names: Sequence[str]) -> dict[str, Tool]:
    """Load tools from the named entry points; each returns an iterable of Tool."""
    available = {ep.name: ep for ep in entry_points(group=ENTRY_POINT_GROUP)}
    tools: dict[str, Tool] = {}
    for name in names:
        if name not in available:
            raise ConfigError(
                f"plugin {name!r} not found in entry-point group {ENTRY_POINT_GROUP}"
            )
        provider = available[name].load()
        for tool in provider():
            add_tool(tools, tool.name, tool)
    return tools


def add_tool(registry: dict[str, Tool], key: str, tool: Tool) -> None:
    if key in registry:
        raise ConfigError(f"tool {key!r} is defined twice")
    registry[key] = tool


def resolve_tools(
    requested: Iterable[str],
    task_tools: Sequence[Tool],
    registry: Mapping[str, Tool],
    *,
    allow_write: bool,
) -> dict[str, Tool]:
    """Tools for one task, keyed by the name the model sees."""
    chosen: dict[str, Tool] = {}
    for key in requested:
        if key not in registry:
            raise ConfigError(f"tool {key!r} is not available (plugin, project or MCP)")
        tool = registry[key]
        if tool.name in chosen:
            raise ConfigError(f"two tools are named {tool.name!r}")
        chosen[tool.name] = tool
    for tool in task_tools:
        if tool.name in chosen:
            raise ConfigError(f"two tools are named {tool.name!r}")
        chosen[tool.name] = tool
    writes = sorted(t.name for t in chosen.values() if not t.read_only)
    if writes and not allow_write:
        raise ConfigError(
            "write tools need budget.allow_write_tools: " + ", ".join(writes)
        )
    return chosen
