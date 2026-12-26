# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MCP tool support in the Responses API."""

from __future__ import annotations

import asyncio
import socket
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import uvicorn
from openai_harmony import ToolDescription, ToolNamespaceConfig

import vllm.entrypoints.mcp.tool_server as tool_server_module
from vllm.entrypoints.mcp.tool_server import (
    MCPToolServer,
    init_tool_server,
    post_process_tools_description,
)


@pytest.mark.asyncio
async def test_init_tool_server_without_configuration():
    args = SimpleNamespace(tool_server=None)

    assert await init_tool_server(args) is None


@pytest.mark.asyncio
async def test_init_tool_server_with_mcp_url(monkeypatch: pytest.MonkeyPatch):
    server = MagicMock()
    server.add_tool_server = AsyncMock()
    monkeypatch.setattr(tool_server_module, "MCPToolServer", lambda: server)

    result = await init_tool_server(SimpleNamespace(tool_server="http://mcp.test"))

    assert result is server
    server.add_tool_server.assert_awaited_once_with("http://mcp.test")


@asynccontextmanager
async def _serve_paged_mcp_server(pages: dict[str | None, tuple[str, str | None]]):
    """Serve a real MCP SSE server that paginates tools/list and yield its address.

    Args:
        pages: Maps each request cursor to the tool on that page and the
            `next_cursor` to return with it.

    """
    pytest.importorskip("mcp")
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ListToolsResult

    class PagedMCPServer(MCPServer):
        # MCPServer has no public pagination API, so override its tools/list handler.
        async def _handle_list_tools(self, ctx, params):
            name, next_cursor = pages[params.cursor if params else None]
            tools = [tool for tool in await self.list_tools() if tool.name == name]
            return ListToolsResult(tools=tools, next_cursor=next_cursor)

    def handler() -> str:
        return "ok"

    app = PagedMCPServer("paged")
    for name, _ in pages.values():
        app.add_tool(handler, name=name)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        uvicorn_server = uvicorn.Server(
            uvicorn.Config(app.sse_app(), log_level="error")
        )
        serve_task = asyncio.create_task(uvicorn_server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(10):
                while not uvicorn_server.started:
                    await asyncio.sleep(0.01)
            yield f"127.0.0.1:{sock.getsockname()[1]}"
        finally:
            uvicorn_server.should_exit = True
            await serve_task


@pytest.mark.skip_global_cleanup
class TestMCPToolServerUnit:
    """Test MCP tool description processing and filtering.

    Note: The wildcard "*" is normalized to None by
    _extract_allowed_tools_from_mcp_requests before reaching this layer,
    so we only test None and specific tool filtering here.
    See responses/test_serving_responses.py for "*" normalization tests.
    """

    def test_get_tool_description(self):
        pytest.importorskip("mcp")

        server = MCPToolServer()
        tool1 = ToolDescription.new(
            name="tool1", description="First", parameters={"type": "object"}
        )
        tool2 = ToolDescription.new(
            name="tool2", description="Second", parameters={"type": "object"}
        )
        tool3 = ToolDescription.new(
            name="tool3", description="Third", parameters={"type": "object"}
        )

        server.harmony_tool_descriptions = {
            "test_server": ToolNamespaceConfig(
                name="test_server",
                description="test",
                tools=[tool1, tool2, tool3],
            )
        }

        # Nonexistent server
        assert server.get_tool_description("nonexistent") is None

        # None (no filter) - returns all tools
        result = server.get_tool_description("test_server", allowed_tools=None)
        assert result is not None
        assert len(result.tools) == 3

        # Filter to specific tools
        result = server.get_tool_description(
            "test_server", allowed_tools=["tool1", "tool3"]
        )
        assert result is not None
        assert len(result.tools) == 2
        assert result.tools[0].name == "tool1"
        assert result.tools[1].name == "tool3"

        # Single tool
        result = server.get_tool_description("test_server", allowed_tools=["tool2"])
        assert result is not None
        assert len(result.tools) == 1
        assert result.tools[0].name == "tool2"

        # No matching tools - returns None
        result = server.get_tool_description(
            "test_server", allowed_tools=["nonexistent"]
        )
        assert result is None

        # Empty list - returns None
        assert server.get_tool_description("test_server", allowed_tools=[]) is None

    def test_post_process_tools_description_uses_trim_schema_result(self, monkeypatch):
        mcp_types = pytest.importorskip("mcp.types")
        tool = mcp_types.Tool(
            name="tool",
            input_schema={"type": "object"},
        )
        result = mcp_types.ListToolsResult(tools=[tool])
        trimmed_schema = {"type": "object", "properties": {}}

        monkeypatch.setattr(
            "vllm.entrypoints.mcp.tool_server.trim_schema",
            lambda _schema: trimmed_schema,
        )

        post_process_tools_description(result)

        assert tool.input_schema is trimmed_schema

    def test_post_process_tools_description_honors_meta_opt_out(self):
        mcp_types = pytest.importorskip("mcp.types")
        included = mcp_types.Tool(
            name="included",
            input_schema={"type": "object"},
        )
        excluded = mcp_types.Tool(
            name="excluded",
            input_schema={"type": "object"},
            meta={"include_in_prompt": False},
        )
        result = mcp_types.ListToolsResult(tools=[included, excluded])

        post_process_tools_description(result)

        assert result.tools == [included]

    @pytest.mark.asyncio
    async def test_add_tool_server_accepts_tools_without_description(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        # MCP tool descriptions are optional, harmony's are not.
        mcp_types = pytest.importorskip("mcp.types")
        tools = mcp_types.ListToolsResult(
            tools=[
                mcp_types.Tool(name="no_desc", input_schema={"type": "object"}),
                mcp_types.Tool(
                    name="with_desc",
                    description="Has one.",
                    input_schema={"type": "object"},
                ),
            ]
        )
        init = mcp_types.InitializeResult(
            protocol_version="2025-06-18",
            capabilities=mcp_types.ServerCapabilities(),
            server_info=mcp_types.Implementation(name="srv", version="1"),
        )
        monkeypatch.setattr(
            tool_server_module,
            "list_server_and_tools",
            AsyncMock(return_value=(init, tools)),
        )

        server = MCPToolServer()
        await server.add_tool_server("localhost:8000")

        cfg = server.get_tool_description("srv")
        assert cfg is not None
        assert {t.name: t.description for t in cfg.tools} == {
            "no_desc": "",
            "with_desc": "Has one.",
        }

    def test_builtin_tools_consistency(self):
        """MCP_BUILTIN_TOOLS must match BUILTIN_TOOL_TO_MCP_SERVER_LABEL values."""
        from vllm.entrypoints.openai.parser.harmony_utils import (
            BUILTIN_TOOL_TO_MCP_SERVER_LABEL,
            MCP_BUILTIN_TOOLS,
        )

        assert set(BUILTIN_TOOL_TO_MCP_SERVER_LABEL.values()) == MCP_BUILTIN_TOOLS, (
            f"MCP_BUILTIN_TOOLS {MCP_BUILTIN_TOOLS} does not match "
            f"BUILTIN_TOOL_TO_MCP_SERVER_LABEL values "
            f"{set(BUILTIN_TOOL_TO_MCP_SERVER_LABEL.values())}"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("pages", "expected_tools"),
        [
            ({None: ("only_page", None)}, ["only_page"]),
            (
                {
                    None: ("first_page", "page2"),
                    "page2": ("second_page", "page3"),
                    "page3": ("third_page", None),
                },
                ["first_page", "second_page", "third_page"],
            ),
        ],
        ids=["single_page", "multiple_pages"],
    )
    async def test_add_tool_server_advertises_tools_from_every_page(
        self, pages, expected_tools
    ):
        async with _serve_paged_mcp_server(pages) as address:
            server = MCPToolServer()
            await server.add_tool_server(address)

        description = server.get_tool_description("paged")
        assert description is not None
        assert [tool.name for tool in description.tools] == expected_tools

    @pytest.mark.asyncio
    async def test_add_tool_server_rejects_repeated_cursor(self):
        pages = {None: ("first_page", "page2"), "page2": ("second_page", "page2")}

        async with asyncio.timeout(30):
            async with _serve_paged_mcp_server(pages) as address:
                with pytest.raises(ExceptionGroup) as exc_group:
                    await MCPToolServer().add_tool_server(address)
                assert exc_group.group_contains(
                    ValueError, match="duplicate tools/list"
                )

    @pytest.mark.asyncio
    async def test_list_server_and_tools_clears_next_cursor(self):
        pages = {None: ("first_page", "page2"), "page2": ("second_page", None)}

        async with _serve_paged_mcp_server(pages) as address:
            _, result = await tool_server_module.list_server_and_tools(
                f"http://{address}/sse"
            )

        assert [tool.name for tool in result.tools] == ["first_page", "second_page"]
        assert result.next_cursor is None

    @pytest.mark.asyncio
    async def test_add_tool_server_rejects_endless_pagination(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(tool_server_module, "MAX_TOOLS_LIST_PAGES", 3)
        # Every page points to a new cursor, so the walk only ends at the cap.
        pages = {
            None: ("first_page", "page2"),
            "page2": ("second_page", "page3"),
            "page3": ("third_page", "page4"),
        }

        async with asyncio.timeout(30):
            async with _serve_paged_mcp_server(pages) as address:
                with pytest.raises(ExceptionGroup) as exc_group:
                    await MCPToolServer().add_tool_server(address)
                assert exc_group.group_contains(ValueError, match="exceeded 3 pages")
