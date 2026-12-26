"""MCP client: expose allowlisted tools from MCP servers as harness tools.

A project lists its servers under `mcp_servers`, each with an explicit
allowlist of tool names. Only servers that a task actually uses are started.
Tool results from a server are untrusted data: they go back to the model as
tool output, never into the system prompt or configuration.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Collection, Generator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import httpx2
from mcp import Client, StdioServerParameters
from mcp.client.stdio import get_default_environment
from mcp.types import CallToolResult, TextContent

from .config import ConfigError, McpServerConfig
from .tools import Tool, ToolError


class _HeaderAuth(httpx2.Auth):
    """Adds fixed headers (for example a gateway key) to every HTTP request."""

    def __init__(self, headers: Mapping[str, str]) -> None:
        self._headers = dict(headers)

    def auth_flow(
        self, request: httpx2.Request
    ) -> Generator[httpx2.Request, httpx2.Response, None]:
        request.headers.update(self._headers)
        yield request


def _client(config: McpServerConfig) -> Client:
    if config.command is not None:
        # Start from the SDK's minimal environment rather than ours, so the
        # server sees only what the configuration gives it.
        env = {**get_default_environment(), **config.env}
        params = StdioServerParameters(
            command=config.command, args=config.args, env=env
        )
        return Client(params, read_timeout_seconds=config.timeout_seconds)
    assert config.url is not None
    auth = _HeaderAuth(config.headers) if config.headers else None
    return Client(config.url, read_timeout_seconds=config.timeout_seconds, auth=auth)


def _result_text(result: CallToolResult) -> str:
    if result.structured_content is not None:
        text = json.dumps(result.structured_content, ensure_ascii=False)
    else:
        text = "\n".join(
            block.text for block in result.content if isinstance(block, TextContent)
        )
    if result.is_error:
        raise ToolError(text or "the MCP tool reported an error")
    return text


async def tools_from_client(
    server: str, client: Client, config: McpServerConfig, wanted: Collection[str]
) -> dict[str, Tool]:
    """Wrap the wanted tools of an open MCP client, keyed as "server.tool"."""
    listed: dict[str, Any] = {}
    cursor: str | None = None
    while True:
        page = await client.list_tools(cursor=cursor)
        listed.update({t.name: t for t in page.tools})
        cursor = page.next_cursor
        if not cursor:
            break
    missing = sorted(set(wanted) - listed.keys())
    if missing:
        raise ConfigError(f"MCP server {server!r} has no tools named {missing}")

    def caller(name: str) -> Any:
        async def call(arguments: dict[str, Any]) -> str:
            result = await client.call_tool(
                name, arguments, read_timeout_seconds=config.timeout_seconds
            )
            return _result_text(result)

        return call

    return {
        f"{server}.{name}": Tool(
            name=f"{server}__{name}".replace(".", "_"),
            description=listed[name].description or "",
            parameters=listed[name].input_schema,
            call=caller(name),
            read_only=config.read_only,
            kind="extension",
        )
        for name in wanted
    }


@asynccontextmanager
async def open_mcp_tools(
    servers: Mapping[str, McpServerConfig], requested: Collection[str]
) -> AsyncIterator[dict[str, Tool]]:
    """Start the servers that `requested` refers to and yield their tools."""
    tools: dict[str, Tool] = {}
    async with AsyncExitStack() as stack:
        for server, config in servers.items():
            wanted = [t for t in config.tools if f"{server}.{t}" in requested]
            if not wanted:
                continue
            client = await stack.enter_async_context(_client(config))
            tools.update(await tools_from_client(server, client, config, wanted))
        yield tools
