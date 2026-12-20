# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import openai
import pytest

MODEL = "meta-models/Muse-Glimmer-1.5-30B"


@pytest.fixture(scope="module")
def model_name():
    return MODEL


@pytest.fixture(scope="module")
def client():
    from tests.utils import RemoteOpenAIServer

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
@pytest.mark.parametrize("text", ['{"a": 1, "b": [2, 3]}', '[{"id": "sheet-1"}]'])
def test_responses_string_arguments(
    client: openai.OpenAI, model_name, stream, namespaced, text
):
    function = {
        "type": "function",
        "name": "write_file",
        "description": (
            "Write text to a file. text is raw file content. Call exactly once."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "args": {"type": "array", "items": {"type": "string"}},
                "text": {"type": "string"},
                "count": {"type": "integer"},
                "overwrite": {"type": "boolean"},
                "metadata": {
                    "type": "object",
                    "properties": {"source": {"type": "string"}},
                    "required": ["source"],
                },
            },
            "required": ["args", "text", "count", "overwrite", "metadata"],
        },
    }
    tools = [function]
    if namespaced:
        tools = [
            {
                "type": "namespace",
                "name": "mcp__demo",
                "description": "File tools",
                "tools": tools,
            }
        ]
    result = client.responses.create(
        model=model_name,
        stream=stream,
        temperature=0,
        max_output_tokens=2048,
        reasoning={"effort": "low"},
        tools=tools,
        tool_choice="required",
        input="Call write_file exactly once. Set args to the three strings a.json, "
        "123, true; count to integer 2; overwrite to boolean true; "
        'metadata to object {"source":"test"}. Set text to the following exact '
        "file contents, preserving it as a string:\n" + text,
    )
    if stream:
        final = None
        deltas = {}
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
    assert call.name == "write_file"
    assert call.namespace == ("mcp__demo" if namespaced else None)
    if stream:
        assert deltas[call.id] == call.arguments
    arguments = json.loads(call.arguments)
    json.dumps(arguments, allow_nan=False)
    assert isinstance(arguments["text"], str)
    assert json.loads(arguments["text"]) == json.loads(text)
    assert arguments["args"] == ["a.json", "123", "true"]
    assert type(arguments["count"]) is int and arguments["count"] == 2
    assert arguments["overwrite"] is True
    assert arguments["metadata"] == {"source": "test"}
