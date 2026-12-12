# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast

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
    # `_parse_tool_arguments` currently serializes non-primitive values via
    # `str(v)` (Python repr). Parse nested containers with `ast.literal_eval`
    # so the test checks against truncation without pinning single-quoted reprs.
    text = 'call:search{filter:{city:<|"|>Paris<|"|>},limit:5}'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]["name"] == "search"
    assert set(calls[0]["arguments"]) == {"filter", "limit"}
    assert ast.literal_eval(calls[0]["arguments"]["filter"]) == {"city": "Paris"}
    assert calls[0]["arguments"]["limit"] == "5"


def test_parse_fallback_list_of_nested_objects():
    text = "call:f{xs:[{a:1},{a:2}],n:3}"
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]["name"] == "f"
    assert ast.literal_eval(calls[0]["arguments"]["xs"]) == [
        {"a": "1"},
        {"a": "2"},
    ]
    assert calls[0]["arguments"]["n"] == "3"


def test_parse_fallback_braces_and_call_like_text_inside_string_literal():
    text = (
        'call:format{template:<|"|>Hello {name}! call:g{z:1}<|"|>,name:<|"|>Ada<|"|>}'
    )
    assert parse_tool_calls(text) == [
        {
            "name": "format",
            "arguments": {
                "template": "Hello {name}! call:g{z:1}",
                "name": "Ada",
            },
        }
    ]


def test_parse_fallback_multiple_calls_with_nested_braces():
    text = '<call>first{nested:{a:1,b:2}} call:second{msg:<|"|>{ok}<|"|>,count:3}'
    calls = parse_tool_calls(text)
    assert len(calls) == 2
    assert calls[0]["name"] == "first"
    assert ast.literal_eval(calls[0]["arguments"]["nested"]) == {
        "a": "1",
        "b": "2",
    }
    assert calls[1] == {
        "name": "second",
        "arguments": {"msg": "{ok}", "count": "3"},
    }


def test_parse_fallback_skips_unclosed_call_and_continues():
    text = "call:broken{a:{b:1} call:ok{x:42}"
    assert _extract_braced_args("{a:{b:1}", 0) is None
    assert parse_tool_calls(text) == [{"name": "ok", "arguments": {"x": "42"}}]


def test_parse_fallback_unclosed_call_ignores_quoted_inner_call():
    # Outer `}` of `write` is missing, so `call:ping{}` is inside `<|"|>...<|"|>`
    # and must not be extracted; a subsequent unquoted `call:ok{}` is recovered.
    only_unclosed = 'call:write{text:<|"|>example call:ping{}<|"|>'
    assert parse_tool_calls(only_unclosed) == []

    with_trailing_valid = 'call:write{text:<|"|>example call:ping{}<|"|> call:ok{}'
    assert parse_tool_calls(with_trailing_valid) == [{"name": "ok", "arguments": {}}]

    unclosed_quote = 'call:write{text:<|"|>example call:ping{}'
    assert parse_tool_calls(unclosed_quote) == []


def test_parse_fallback_truncated_mid_call_returns_empty():
    assert parse_tool_calls("call:f{a:{b:1},c:2") == []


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
