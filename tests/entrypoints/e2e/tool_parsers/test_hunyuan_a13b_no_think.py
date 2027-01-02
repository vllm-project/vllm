# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
import regex as re

from tests.utils import VLLM_PATH, RemoteOpenAIServer

pytestmark = pytest.mark.skip_rust_frontend("no hunyuan_a13b tool or reasoning parser")

# A small stand-in for the 80B Hunyuan A13B. With the Hunyuan tokenizer and
# template the server renders and parses what Hunyuan A13B would; the regex
# pins the reply, from the first token since the model cannot write it itself.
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
REPLY = (
    "<answer>\n"
    '<tool_calls>[{"name": "get_weather", "arguments": {"city": "Tokyo"}}]</tool_calls>'
    "\n</answer>"
)


@pytest.fixture(scope="module")
def server():
    args = [
        "--tokenizer",
        "tencent/Hunyuan-A13B-Instruct",
        "--chat-template",
        str(VLLM_PATH / "examples" / "tool_chat_template_hunyuan_a13b.jinja"),
        "--reasoning-parser",
        "hunyuan_a13b",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hunyuan_a13b",
        "--structured-outputs-config",
        json.dumps({"enable_in_reasoning": True}),
        "--enforce-eager",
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
def test_tool_call_without_thinking(server, stream):
    """enable_thinking=False ends the prompt with "</think>\\n", so the reply
    starts with "<answer>\\n" and the tool call follows."""
    with server.get_client() as client:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Weather in Tokyo?"}],
            tools=TOOLS,
            temperature=0,
            # The parser matches token ids. Make the stand-in write "<answer>\n"
            # as the same three tokens Hunyuan A13B does, not letter by letter.
            logit_bias={"27": 100, "9399": 100, "397": 100},
            max_tokens=128,
            stream=stream,
            extra_body={
                "structured_outputs": {"regex": re.escape(REPLY)},
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        if stream:
            reasoning = ""
            streamed: dict[int, list[str]] = {}
            for chunk in response:
                delta = chunk.choices[0].delta
                reasoning += getattr(delta, "reasoning", None) or ""
                for call in delta.tool_calls or []:
                    entry = streamed.setdefault(call.index, ["", ""])
                    entry[0] += call.function.name or ""
                    entry[1] += call.function.arguments or ""
            calls = [entry for _, entry in sorted(streamed.items())]
        else:
            message = response.choices[0].message
            reasoning = getattr(message, "reasoning", None) or ""
            assert message.content is None
            calls = [
                [call.function.name, call.function.arguments]
                for call in message.tool_calls or []
            ]

    assert reasoning == ""
    assert calls == [["get_weather", '{"city": "Tokyo"}']]
