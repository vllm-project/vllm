# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
import regex as re
import requests

from tests.utils import RemoteOpenAIServer
from vllm.parser.plamo3 import BEGIN_THINK, END_THINK

pytestmark = pytest.mark.skip_rust_frontend("has no `plamo3` parser")

MODEL = "pfnet/plamo-3-0.8b-fin-instruct"
CITY_PATTERN = "^[a-z]+$"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Get the weather of a city.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "pattern": CITY_PATTERN}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }
]


@pytest.fixture(scope="module")
def server():
    args = [
        "--trust-remote-code",
        "--enforce-eager",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "plamo3",
        "--reasoning-parser",
        "plamo3",
        "--max-model-len",
        "1024",
        "--max-num-seqs",
        "2",
        "--gpu-memory-utilization",
        "0.2",
    ]
    with RemoteOpenAIServer(MODEL, args, max_wait_seconds=480) as server:
        yield server


def test_tool_call_that_ends_reasoning_follows_the_schema(server):
    """The model repeats the call in the prompt, whose city the schema rejects, and
    goes from thinking to the tool block without closing its reasoning."""
    call = {"name": "weather", "arguments": '{"city": "Tokyo"}'}
    with server.get_client() as client:
        choice = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "user", "content": "What is the weather in Tokyo?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "1", "type": "function", "function": call}],
                },
            ],
            tools=TOOLS,
            tool_choice="required",
            temperature=0,
            max_tokens=128,
            extra_body={"return_token_ids": True},
        ).choices[0]
    output = requests.post(
        server.url_for("detokenize"), json={"model": MODEL, "tokens": choice.token_ids}
    ).json()["prompt"]
    # The tool block in the prompt does not stop the model from thinking.
    assert output.startswith(BEGIN_THINK)
    assert END_THINK not in output
    arguments = json.loads(choice.message.tool_calls[0].function.arguments)
    assert re.search(CITY_PATTERN, arguments["city"])
