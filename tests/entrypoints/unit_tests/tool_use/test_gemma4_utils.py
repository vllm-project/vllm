# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.tool_parsers.gemma4_utils import (
    _extract_braced_args,
    has_tool_response_tag,
    parse_tool_calls,
)


def test_parse_standard_tool_call():
    text = '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>'
    assert parse_tool_calls(text) == [
        {"name": "get_weather", "arguments": {"city": "Paris"}}
    ]


def test_parse_fallback_nested_object_and_trailing_args():
    text = 'call:search{filter:{city:<|"|>Paris<|"|>},limit:5}'
    assert parse_tool_calls(text) == [
        {
            "name": "search",
            "arguments": {"filter": "{'city': 'Paris'}", "limit": "5"},
        }
    ]


def test_parse_fallback_braces_inside_string_literal():
    text = 'call:format{template:<|"|>Hello {name}!<|"|>,name:<|"|>Ada<|"|>}'
    assert parse_tool_calls(text) == [
        {
            "name": "format",
            "arguments": {"template": "Hello {name}!", "name": "Ada"},
        }
    ]


def test_parse_fallback_multiple_calls_with_nested_braces():
    text = '<call>first{nested:{a:1,b:2}} call:second{msg:<|"|>{ok}<|"|>,count:3}'
    assert parse_tool_calls(text) == [
        {"name": "first", "arguments": {"nested": "{'a': '1', 'b': '2'}"}},
        {"name": "second", "arguments": {"msg": "{ok}", "count": "3"}},
    ]


def test_parse_fallback_skips_unclosed_call_and_continues():
    text = "call:broken{a:{b:1} call:ok{x:42}"
    assert _extract_braced_args("{a:{b:1}", 0) is None
    assert parse_tool_calls(text) == [{"name": "ok", "arguments": {"x": "42"}}]


def test_parse_strict_ignores_fallback():
    text = 'call:search{filter:{city:<|"|>Paris<|"|>},limit:5}'
    assert parse_tool_calls(text, strict=True) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<|tool_call>call:f{}<tool_call|><|tool_response>", True),
        ("<|tool_call>call:f{}<tool_call|><|tool_response>  \n", True),
        ("<|tool_call>call:f{}<tool_call|><eos>", False),
    ],
)
def test_has_tool_response_tag(text: str, expected: bool):
    assert has_tool_response_tag(text) is expected
