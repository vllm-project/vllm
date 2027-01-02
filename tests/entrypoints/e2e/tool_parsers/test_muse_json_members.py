# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse single-parameter recovery and Responses compatibility."""

import json

import httpx
import pytest

from tests.utils import RemoteOpenAIServer
from vllm.tokenizers import get_tokenizer

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
WRITE = {
    "name": "write",
    "description": "Write text to the listed paths. Call exactly once.",
    "parameters": {
        "type": "object",
        "properties": {
            "paths": {"type": "array", "items": {"type": "string"}},
            "text": {"type": "string"},
        },
        "required": ["paths", "text"],
    },
}


@pytest.fixture(scope="module")
def client():
    args = [
        "--enforce-eager",
        "--language-model-only",
        "--quantization",
        "fp8",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "1",
        "--gpu-memory-utilization",
        "0.95",
        "--enable-scale-out",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "muse",
        "--reasoning-parser",
        "muse",
    ]
    with RemoteOpenAIServer(MODEL, args) as server, server.get_client() as client:
        yield client


@pytest.mark.skip_rust_frontend("Exercises the Python Muse parser via derender")
@pytest.mark.parametrize("ending", ["", "}"])
def test_derender_merged_array_parameter(client, ending):
    # Feed fixed generation tokens so a well-formed model call cannot pass this test.
    raw = (
        ' to=write<|message|><atem:function_calls>\n<atem:invoke name="write">\n'
        '<atem:parameter name="paths">["a.txt"], "text": "hello"'
        f"{ending}</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
    )
    token_ids = get_tokenizer(MODEL).encode(raw, add_special_tokens=False)
    response = httpx.post(
        f"{client.base_url}chat/completions/derender",
        json={
            "model": MODEL,
            "generate_response": {
                "request_id": "muse",
                "choices": [
                    {"index": 0, "token_ids": token_ids, "finish_reason": "stop"}
                ],
            },
            "prompt_tokens": 1,
            "chat_request": {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Write a file."}],
                "tools": [{"type": "function", "function": WRITE}],
                "tool_choice": "auto",
                "skip_special_tokens": False,
            },
        },
    )
    assert response.status_code == 200, response.text
    calls = response.json()["choices"][0]["message"]["tool_calls"]
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "write"
    assert json.loads(calls[0]["function"]["arguments"]) == {
        "paths": ["a.txt"],
        "text": "hello",
    }


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("namespaced", [False, True])
def test_responses_array_followed_by_string(client, stream, namespaced):
    tools = [{"type": "function", **WRITE}]
    if namespaced:
        tools = [
            {
                "type": "namespace",
                "name": "files",
                "description": "File tools",
                "tools": tools,
            }
        ]
    result = client.responses.create(
        model=MODEL,
        stream=stream,
        temperature=0,
        max_output_tokens=1024,
        reasoning={"effort": "low"},
        tools=tools,
        tool_choice="required",
        input='Call write exactly once with paths ["a.txt"] and text "hello".',
    )
    deltas = {}
    if stream:
        final = None
        for event in result:
            if event.type == "response.function_call_arguments.delta":
                deltas[event.item_id] = deltas.get(event.item_id, "") + event.delta
            elif event.type == "response.completed":
                final = event.response
        assert final is not None
    else:
        final = result
    calls = [item for item in final.output if item.type == "function_call"]
    assert len(calls) == 1
    call = calls[0]
    assert (call.name, call.namespace) == ("write", "files" if namespaced else None)
    if stream:
        assert deltas[call.id] == call.arguments
    assert json.loads(call.arguments) == {"paths": ["a.txt"], "text": "hello"}
