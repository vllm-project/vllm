# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MCP tool support in the Responses API."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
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
    async def test_list_server_and_tools_pagination(self, monkeypatch):
        """Test that list_server_and_tools collects all pages using next_cursor."""
        from contextlib import asynccontextmanager

        mcp_types = pytest.importorskip("mcp.types")

        from vllm.entrypoints.mcp.tool_server import list_server_and_tools

        tool1 = mcp_types.Tool(name="tool1", input_schema={"type": "object"})
        tool2 = mcp_types.Tool(name="tool2", input_schema={"type": "object"})
        tool3 = mcp_types.Tool(name="tool3", input_schema={"type": "object"})

        page1 = mcp_types.ListToolsResult(tools=[tool1], nextCursor="cursor_page2")
        page2 = mcp_types.ListToolsResult(tools=[tool2, tool3], nextCursor=None)

        mock_session = MagicMock()
        mock_session.initialize = AsyncMock(return_value=MagicMock())

        async def mock_list_tools(params=None):
            if params is None or params.cursor is None:
                return page1
            elif params.cursor == "cursor_page2":
                return page2
            raise ValueError(f"Unexpected cursor: {params.cursor}")

        mock_session.list_tools = AsyncMock(side_effect=mock_list_tools)

        @asynccontextmanager
        async def mock_sse_client(url):
            yield (MagicMock(), MagicMock())

        class MockClientSession:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return mock_session

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                pass

        monkeypatch.setattr("mcp.client.sse.sse_client", mock_sse_client)
        monkeypatch.setattr("mcp.ClientSession", MockClientSession)

        _, list_tools_response = await list_server_and_tools(
            "http://localhost:8000/sse"
        )

        assert [t.name for t in list_tools_response.tools] == [
            "tool1",
            "tool2",
            "tool3",
        ]
        assert list_tools_response.next_cursor is None
        assert mock_session.list_tools.await_count == 2
