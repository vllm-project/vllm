# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import pytest
import requests

from tests.utils import RemoteOpenAIServer

MODEL = os.environ.get("QWEN4_TEST_MODEL", "Qwen/Qwen4-35B-A3B-FP8")
pytestmark = pytest.mark.skip_rust_frontend(
    "Qwen4 native Rust encoding does not support tool_reference parts"
)


@pytest.fixture(scope="module")
def server():
    with RemoteOpenAIServer(
        MODEL,
        [
            "--served-model-name",
            "qwen4",
            "--trust-remote-code",
            "--max-model-len",
            "4096",
            "--max-num-seqs",
            "2",
            "--enforce-eager",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen4",
            "--reasoning-parser",
            "qwen4",
        ],
        max_wait_seconds=600,
    ) as remote_server:
        yield remote_server


def test_discovered_tool_can_be_called(server):
    """A ToolSearch reference must survive counting, generation and tool replay."""
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    payload = {
        "model": "qwen4",
        "max_tokens": 256,
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "tool_choice": {"type": "tool", "name": "search_docs"},
        "tools": [
            {
                "name": "ToolSearch",
                "description": "Discover available tools",
                "input_schema": schema,
            },
            {
                "name": "search_docs",
                "description": "Search documentation",
                "input_schema": schema,
                "defer_loading": True,
            },
        ],
        "messages": [
            {"role": "user", "content": "Search the vLLM documentation."},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "find",
                        "name": "ToolSearch",
                        "input": {"query": "documentation search"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "find",
                        "content": [
                            {"type": "tool_reference", "tool_name": "search_docs"},
                            {"type": "text", "text": "Use the discovered tool now."},
                        ],
                    }
                ],
            },
        ],
    }
    counted = requests.post(
        server.url_for("v1/messages/count_tokens"), json=payload, timeout=60
    )
    assert counted.status_code == 200, counted.text
    assert counted.json()["input_tokens"] > 0
    response = requests.post(server.url_for("v1/messages"), json=payload, timeout=120)
    assert response.status_code == 200, response.text
    message = response.json()
    call = next(b for b in message["content"] if b["type"] == "tool_use")
    assert call["name"] == "search_docs"
    assert isinstance(call["input"]["query"], str) and call["input"]["query"]
    payload["tool_choice"] = {"type": "none"}
    payload["messages"].extend(
        [
            {"role": "assistant", "content": message["content"]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": call["id"],
                        "content": "The documentation URL is https://docs.vllm.ai/",
                    },
                    {
                        "type": "text",
                        "text": "Reply with that URL. Do not call more tools.",
                    },
                ],
            },
        ]
    )
    response = requests.post(server.url_for("v1/messages"), json=payload, timeout=120)
    assert response.status_code == 200, response.text
    assert any("docs.vllm.ai" in b.get("text", "") for b in response.json()["content"])
