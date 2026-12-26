# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
OUTPUT = (
    '<tool_calls>[{"name": "get_weather", "arguments": {"city": "Tokyo"}}]</tool_calls>'
)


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


@pytest.mark.parametrize("stream_interval", [10, 64])
def test_tool_call_arguments_with_stream_interval(server, stream_interval):
    """After the first token, an interval of 10 sends the tool name and its
    arguments in one delta, and 64 sends the rest of the reply in one delta."""
    with server.get_client() as client:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Weather in Tokyo?"}],
            tools=TOOLS,
            temperature=0,
            max_tokens=64,
            stream=True,
            extra_body={
                # Pin the model output, so only serving and parsing are tested.
                "structured_outputs": {"regex": re.escape(OUTPUT)},
                "stream_interval": stream_interval,
            },
        )
        streamed: dict[int, list[str]] = {}
        for chunk in response:
            for call in chunk.choices[0].delta.tool_calls or []:
                entry = streamed.setdefault(call.index, ["", ""])
                entry[0] += call.function.name or ""
                entry[1] += call.function.arguments or ""

    assert list(streamed.values()) == [["get_weather", '{"city": "Tokyo"}']]
