# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Regression test: non-dict tool property values must not raise in the step3 parser.

Before the fix, properties=[] or properties="x" raises
  AttributeError: 'list'/'str' object has no attribute 'get'
at _cast_arguments (step3_tool_parser.py:100).

After the fix, the parser returns the tool call with uncoerced arguments.
"""

import json
from unittest.mock import MagicMock

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.tool_parsers.step3_tool_parser import Step3ToolParser

TOOL_CALL_TEXT = (
    "<｜tool_calls_begin｜>"
    "<｜tool_call_begin｜>"
    "function"
    "<｜tool_sep｜>"
    '<steptml:invoke name="get_weather">'
    '<steptml:parameter name="zip_code">10001</steptml:parameter>'
    "</steptml:invoke>"
    "<｜tool_call_end｜>"
    "<｜tool_calls_end｜>"
)


def _make_tools(properties):
    return [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "get_weather",
                "parameters": {"type": "object", "properties": properties},
            },
        )
    ]


@pytest.mark.parametrize(
    "properties",
    [
        [],
        "x",
        [1, 2],
        None,
    ],
    ids=["empty-list", "string", "list-of-int", "null"],
)
def test_nondict_properties_preserve_string_argument(properties):
    tools = _make_tools(properties)
    tokenizer = MagicMock()
    parser = Step3ToolParser(tokenizer, tools=tools)
    req = MagicMock(spec=ChatCompletionRequest)
    result = parser.extract_tool_calls(TOOL_CALL_TEXT, req)
    assert result.tools_called
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].function.name == "get_weather"
    arguments = json.loads(result.tool_calls[0].function.arguments)
    assert arguments == {"zip_code": "10001"}


def test_dict_property_still_works():
    tools = _make_tools({"zip_code": {"type": "string"}})
    tokenizer = MagicMock()
    parser = Step3ToolParser(tokenizer, tools=tools)
    req = MagicMock(spec=ChatCompletionRequest)
    result = parser.extract_tool_calls(TOOL_CALL_TEXT, req)
    assert result.tools_called
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].function.name == "get_weather"
