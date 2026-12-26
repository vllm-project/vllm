# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integration tests for MCP tool support in the Responses API."""

from __future__ import annotations

import socket
import threading
from typing import Any

import pytest
import pytest_asyncio
from openai import BadRequestError, OpenAI
from openai_harmony import Message

from tests.utils import RemoteOpenAIServer

from .conftest import (
    BASE_TEST_ENV,
    events_contain_type,
    log_response_diagnostics,
    retry_for_tool_call,
    retry_streaming_for,
    validate_streaming_event_stack,
)

pytestmark = pytest.mark.skip_rust_frontend(
    "does not support --tool-server or gpt-oss Harmony"
)

MODEL_NAME = "openai/gpt-oss-20b"

_BASE_SERVER_ARGS = [
    "--enforce-eager",
    "--tool-server",
    "demo",
    "--max_model_len",
    "5000",
]

_PYTHON_TOOL_INSTRUCTION = (
    "You must use the Python tool to execute code. Never simulate execution."
)


def test_mcp_allowlist_rejects_model_generated_call() -> None:
    """A generated function call must not bypass the MCP execution policy."""
    import uvicorn
    from mcp.server.mcpserver import MCPServer

    calls: list[str] = []
    mcp_server = MCPServer("python")

    @mcp_server.tool()
    def python(code: str) -> str:
        calls.append(code)
        return "2"

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        listener.listen()
        tool_server = uvicorn.Server(
            uvicorn.Config(mcp_server.sse_app(), log_level="warning")
        )
        thread = threading.Thread(
            target=tool_server.run, kwargs={"sockets": [listener]}, daemon=True
        )
        thread.start()
        try:
            model = "Qwen/Qwen3-0.6B"
            args = [
                "--enforce-eager",
                "--max-model-len",
                "2048",
                "--max-num-seqs",
                "1",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "hermes",
                "--reasoning-parser",
                "qwen3",
                "--tool-server",
                f"127.0.0.1:{port}",
            ]
            env = {
                **BASE_TEST_ENV,
                "VLLM_USE_EXPERIMENTAL_PARSER_CONTEXT": "1",
                "VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS": "code_interpreter",
            }
            with RemoteOpenAIServer(model, args, env_dict=env) as server:
                client = server.get_client().with_options(max_retries=0)
                tools: list[dict[str, Any]] = [
                    {
                        "type": "mcp",
                        "server_label": "code_interpreter",
                        "allowed_tools": ["python"],
                    },
                    {
                        "type": "function",
                        "name": "code_interpreter",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "code": {"type": "string", "enum": ["print(1+1)"]},
                            },
                            "required": ["code"],
                            "additionalProperties": False,
                        },
                    },
                ]
                request = {
                    "model": model,
                    "input": "Use code_interpreter to calculate 1+1.",
                    "tools": tools,
                    "tool_choice": {"type": "function", "name": "code_interpreter"},
                    "temperature": 0.0,
                    "max_output_tokens": 128,
                    "max_tool_calls": 1,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                }
                response = client.responses.create(**request)
                outputs = [
                    item.output for item in response.output if item.type == "mcp_call"
                ]
                assert outputs == ["2"]
                assert calls == ["print(1+1)"]

                tools[0]["allowed_tools"] = []
                with pytest.raises(
                    BadRequestError, match="not permitted by allowed_tools"
                ):
                    client.responses.create(**request)
                assert calls == ["print(1+1)"]
        finally:
            tool_server.should_exit = True
            thread.join(timeout=10)


class TestMCPEnabled:
    """Tests that require MCP tools to be enabled via environment variable."""

    @pytest.fixture(scope="class")
    def mcp_enabled_server(self):
        env_dict = {
            **BASE_TEST_ENV,
            "VLLM_ENABLE_RESPONSES_API_STORE": "1",
            "PYTHON_EXECUTION_BACKEND": "dangerously_use_uv",
            "VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS": ("code_interpreter,container"),
            "VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS": "1",
        }
        with RemoteOpenAIServer(
            MODEL_NAME, list(_BASE_SERVER_ARGS), env_dict=env_dict
        ) as remote_server:
            yield remote_server

    @pytest_asyncio.fixture
    async def client(self, mcp_enabled_server):
        async with mcp_enabled_server.get_async_client() as async_client:
            yield async_client

    @staticmethod
    def _mcp_tools_payload(*, allowed_tools: list[str] | None = None) -> list[dict]:
        tool: dict = {
            "type": "mcp",
            "server_label": "code_interpreter",
            "server_url": "http://localhost:8888",
        }
        if allowed_tools is not None:
            tool["allowed_tools"] = allowed_tools
        return [tool]

    @staticmethod
    def _python_exec_input(code: str = "") -> str:
        if not code:
            code = "import random; print(random.randint(1, 1000000))"
        return f"Execute the following code: {code}"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model_name", [MODEL_NAME])
    async def test_mcp_tool_env_flag_enabled(self, client: OpenAI, model_name: str):
        response = await retry_for_tool_call(
            client,
            model=model_name,
            expected_tool_type="mcp_call",
            input=self._python_exec_input(),
            instructions=_PYTHON_TOOL_INSTRUCTION,
            tools=self._mcp_tools_payload(),
            temperature=0.0,
            extra_body={"enable_response_messages": True},
        )

        assert response.status == "completed"
        log_response_diagnostics(response, label="MCP Enabled")

        tool_call_found = False
        tool_response_found = False
        for message in response.output_messages:
            recipient = message.get("recipient")
            if recipient and recipient.startswith("python"):
                tool_call_found = True
                assert message.get("channel") == "commentary"
            parsed_message = Message.from_dict(message)
            if parsed_message.author.role == "tool" and (
                parsed_message.author.name or ""
            ).startswith("python"):
                tool_response_found = True
                assert message.get("channel") == "commentary"

        assert tool_call_found, (
            f"No Python tool call found. "
            f"Output types: "
            f"{[getattr(o, 'type', None) for o in response.output]}"
        )
        assert tool_response_found, "No Python tool response found"

        for message in response.input_messages:
            assert Message.from_dict(message).author.role != "developer"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model_name", [MODEL_NAME])
    async def test_mcp_tool_with_allowed_tools_star(
        self, client: OpenAI, model_name: str
    ):
        response = await retry_for_tool_call(
            client,
            model=model_name,
            expected_tool_type="mcp_call",
            input=self._python_exec_input(),
            instructions=_PYTHON_TOOL_INSTRUCTION,
            tools=self._mcp_tools_payload(allowed_tools=["*"]),
            temperature=0.0,
            extra_body={"enable_response_messages": True},
        )

        assert response.status == "completed"
        log_response_diagnostics(response, label="MCP Allowed Tools *")

        tool_call_found = any(
            (msg.get("recipient") or "").startswith("python")
            for msg in response.output_messages
        )
        assert tool_call_found, (
            f"No Python tool call with '*'. "
            f"Output types: "
            f"{[getattr(o, 'type', None) for o in response.output]}"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model_name", [MODEL_NAME])
    async def test_mcp_tool_calling_streaming_types(
        self,
        pairs_of_event_types: dict[str, str],
        client: OpenAI,
        model_name: str,
    ):
        def _has_mcp_events(events: list) -> bool:
            return events_contain_type(events, "mcp_call")

        events = await retry_streaming_for(
            client,
            model=model_name,
            validate_events=_has_mcp_events,
            input=("What is 123 * 456? Use Python to calculate the result."),
            tools=[{"type": "mcp", "server_label": "code_interpreter"}],
            instructions=_PYTHON_TOOL_INSTRUCTION,
            temperature=0.0,
        )

        validate_streaming_event_stack(events, pairs_of_event_types)
