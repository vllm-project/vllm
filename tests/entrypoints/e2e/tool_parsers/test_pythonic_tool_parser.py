# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from tests.utils import RemoteOpenAIServer

pytestmark = pytest.mark.skip_rust_frontend("has no pythonic tool parser")

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {"content": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


@pytest.fixture(scope="module")
def server():
    args = [
        "--enforce-eager",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "pythonic",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.5",
    ]
    with RemoteOpenAIServer(MODEL, args, max_wait_seconds=480) as server:
        yield server


@pytest.mark.parametrize("stream", [False, True])
def test_raw_newline_in_string_argument(server, stream):
    """A real line break inside a quoted argument must not drop the calls."""
    # Pin the model output so only serving and parsing are tested.
    regex = r"\[write_file\(content='a" + "\n" + r"b'\), get_time\(\)\]"
    with server.get_client() as client:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Call the tools."}],
            tools=TOOLS,
            tool_choice="auto",
            temperature=0,
            max_tokens=64,
            stream=stream,
            extra_body={"structured_outputs": {"regex": regex}},
        )
        if stream:
            streamed: dict[int, dict] = {}
            for chunk in response:
                for call in chunk.choices[0].delta.tool_calls or []:
                    entry = streamed.setdefault(call.index, {"name": None, "args": ""})
                    entry["name"] = entry["name"] or call.function.name
                    entry["args"] += call.function.arguments or ""
            calls = [(e["name"], e["args"]) for _, e in sorted(streamed.items())]
        else:
            calls = [
                (c.function.name, c.function.arguments)
                for c in response.choices[0].message.tool_calls or []
            ]
    # Compare raw argument strings so a cut-off streamed argument shows as is.
    assert calls == [("write_file", '{"content": "a\\nb"}'), ("get_time", "{}")]
