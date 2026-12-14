# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
import regex as re

from tests.utils import RemoteOpenAIServer

pytestmark = pytest.mark.skip_rust_frontend("no hunyuan_a13b tool parser")

MODEL = "unsloth/functiongemma-270m-it"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
]


@pytest.fixture(scope="module")
def server():
    args = [
        "--enforce-eager",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hunyuan_a13b",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "2",
        "--gpu-memory-utilization",
        "0.05",
    ]
    with RemoteOpenAIServer(MODEL, args, max_wait_seconds=480) as server:
        yield server


@pytest.mark.parametrize("stream", [False, True])
def test_text_before_tool_calls_tag(server, stream):
    """The tag is plain text, so it streams over several tokens."""
    output = (
        'Let me check. <tool_calls>[{"name": "get_weather", '
        '"arguments": {"city": "Tokyo"}}]</tool_calls>'
    )
    with server.get_client() as client:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Weather in Tokyo?"}],
            tools=TOOLS,
            temperature=0,
            max_tokens=64,
            stream=stream,
            extra_body={"structured_outputs": {"regex": re.escape(output)}},
        )
        if stream:
            content = ""
            streamed: dict[int, list[str]] = {}
            for chunk in response:
                delta = chunk.choices[0].delta
                content += delta.content or ""
                for call in delta.tool_calls or []:
                    entry = streamed.setdefault(call.index, ["", ""])
                    entry[0] += call.function.name or ""
                    entry[1] += call.function.arguments or ""
            calls = [(name, args) for _, (name, args) in sorted(streamed.items())]
        else:
            message = response.choices[0].message
            content = message.content
            calls = [
                (c.function.name, c.function.arguments)
                for c in message.tool_calls or []
            ]
    assert content == "Let me check. "
    assert [(name, json.loads(args)) for name, args in calls] == [
        ("get_weather", {"city": "Tokyo"})
    ]
