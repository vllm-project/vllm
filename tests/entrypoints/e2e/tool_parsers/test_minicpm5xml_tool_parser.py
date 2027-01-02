# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest

from tests.utils import RemoteOpenAIServer


@pytest.mark.skip_rust_frontend("The Rust frontend has no MiniCPM5 XML parser")
def test_numeric_arguments_respect_const_and_enum():
    model = "vllm/tiny-random-LlamaForCausalLM"
    args = [
        "--enforce-eager",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "minicpm5",
        "--max-model-len",
        "1024",
    ]
    properties = {
        "cursor": {"anyOf": [{"type": "string"}, {"type": "integer", "const": 0}]},
        "timeout": {"enum": [1, 1.5, "auto"]},
    }
    function = {
        "name": "list_files",
        "parameters": {"type": "object", "properties": properties},
    }
    output = (
        '<function name="list_files"><param name="cursor">12345</param>'
        '<param name="timeout">1.0</param></function>'
    )
    with RemoteOpenAIServer(model, args) as server, server.get_client() as client:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "List the next page."}],
            tools=[{"type": "function", "function": function}],
            tool_choice="auto",
            temperature=0,
            max_tokens=64,
            extra_body={"structured_outputs": {"choice": [output]}},
        )
    (call,) = response.choices[0].message.tool_calls
    assert json.loads(call.function.arguments) == {"cursor": "12345", "timeout": 1.0}
