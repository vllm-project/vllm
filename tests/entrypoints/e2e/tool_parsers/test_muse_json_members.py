# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serving compatibility for the Muse array-parameter recovery path.

Malformed output is covered deterministically in tests/parser/engine/test_muse.py.
"""

import json

import pytest

from tests.utils import RemoteOpenAIServer

MODEL = "meta-models/Muse-Glimmer-1.5-30B"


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
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "muse",
        "--reasoning-parser",
        "muse",
    ]
    with RemoteOpenAIServer(MODEL, args) as server, server.get_client() as client:
        yield client


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("namespaced", [False, True])
def test_responses_array_followed_by_string(client, stream, namespaced):
    tools = [
        {
            "type": "function",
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
    ]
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
