# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for depth-aware top-level JSON `"name"` extraction in `ParserEngine`."""

from __future__ import annotations

import json

import pytest

from tests.parser.engine.conftest import make_mock_tokenizer
from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine, ToolCallSlot
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.granite import TOOL_STRING as GRANITE_TOOL_START
from vllm.parser.granite import GraniteParser
from vllm.parser.ripple import RippleParser
from vllm.parser.utils import JsonStringMemberScan, extract_json_member_object

_VOCAB: dict[str, int] = {
    "<tool_call>": 202,
    "</tool_call>": 203,
}


def _hermes_config(*, with_arg_converter: bool = False) -> ParserEngineConfig:
    converter = None
    if with_arg_converter:

        def converter(raw_args: str, partial: bool) -> str:
            span = extract_json_member_object(raw_args, "arguments")
            if span is None:
                return "" if partial else "{}"
            return span

    return ParserEngineConfig(
        name="hermes_name_scan_test",
        terminals={
            "TOOL_START": "<tool_call>",
            "TOOL_END": "</tool_call>",
        },
        token_id_terminals={
            "TOOL_START": "<tool_call>",
            "TOOL_END": "</tool_call>",
        },
        transitions={
            (ParserState.CONTENT, "TOOL_START"): Transition(
                ParserState.TOOL_ARGS,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
        },
        content_events={
            ParserState.CONTENT: EventType.TEXT_CHUNK,
            ParserState.TOOL_ARGS: EventType.ARG_VALUE_CHUNK,
        },
        arg_converter=converter,
    )


def _stream_deltas(parser: ParserEngine, request, text: str, chunk_size: int):
    parser.initialize_streaming()
    names: dict[int, str] = {}
    args: dict[int, str] = {}
    for start in range(0, len(text), chunk_size):
        chunk = text[start : start + chunk_size]
        delta = parser.parse_delta(chunk, [], request, finished=False)
        for tc in delta.tool_calls if delta and delta.tool_calls else ():
            if tc.function and tc.function.name:
                names[tc.index] = names.get(tc.index, "") + tc.function.name
            if tc.function and tc.function.arguments:
                args[tc.index] = args.get(tc.index, "") + tc.function.arguments
    final = parser.parse_delta("", [], request, finished=True)
    for tc in final.tool_calls if final and final.tool_calls else ():
        if tc.function and tc.function.name:
            names[tc.index] = names.get(tc.index, "") + tc.function.name
        if tc.function and tc.function.arguments:
            args[tc.index] = args.get(tc.index, "") + tc.function.arguments
    return [names[i] for i in sorted(names)], [args.get(i, "") for i in sorted(names)]


@pytest.mark.parametrize(
    ("payload", "expected_name", "expected_args"),
    [
        pytest.param(
            '{"arguments": {"name": "Alice"}, "name": "create_contact"}',
            "create_contact",
            {"name": "Alice"},
            id="nested_name_in_arguments",
        ),
        pytest.param(
            '{"arguments": {"user": {"name": "Alice"}}, "name": "create_contact"}',
            "create_contact",
            {"user": {"name": "Alice"}},
            id="deeply_nested_name",
        ),
        pytest.param(
            '{"arguments": {"items": [{"name": "Alice"}]}, "name": "create_contact"}',
            "create_contact",
            {"items": [{"name": "Alice"}]},
            id="nested_name_in_array_of_objects",
        ),
        pytest.param(
            '{"arguments": {"text": "}, \\"name\\": \\"fake\\"", "path": "C:\\\\"}, '
            '"name": "create_contact"}',
            "create_contact",
            {"text": '}, "name": "fake"', "path": "C:\\"},
            id="braces_and_escapes_in_string_values",
        ),
        pytest.param(
            '{"arguments": "{\\"name\\": \\"Alice\\"}", "name": "create_contact"}',
            "create_contact",
            {"name": "Alice"},
            id="json_encoded_string_arguments",
        ),
        pytest.param(
            '{"kind": "name", "arguments": {"x": 1}, "name": "create_contact"}',
            "create_contact",
            {"x": 1},
            id="top_level_string_value_named_name",
        ),
        pytest.param(
            '{"name": "create_contact", "arguments": {"name": "Alice"}}',
            "create_contact",
            {"name": "Alice"},
            id="outer_name_first",
        ),
        pytest.param(
            '{"arguments": {"name": "Alice"}, "name": "ns\\u002fcreate_contact"}',
            "ns/create_contact",
            {"name": "Alice"},
            id="escaped_unicode_in_outer_name",
        ),
    ],
)
@pytest.mark.parametrize("chunk_size", [1, 7, 16, 1000])
def test_hermes_top_level_name_extraction(
    mock_request, payload, expected_name, expected_args, chunk_size
):
    text = f"<tool_call>{payload}</tool_call>"
    tokenizer = make_mock_tokenizer(_VOCAB)

    non_stream = ParserEngine(
        tokenizer, parser_engine_config=_hermes_config()
    ).extract_tool_calls(text, mock_request)
    assert non_stream.tools_called is True
    assert len(non_stream.tool_calls) == 1
    assert non_stream.tool_calls[0].function.name == expected_name
    assert json.loads(non_stream.tool_calls[0].function.arguments) == expected_args

    stream_parser = ParserEngine(
        tokenizer, parser_engine_config=_hermes_config(with_arg_converter=True)
    )
    names, args = _stream_deltas(stream_parser, mock_request, text, chunk_size)
    assert names == [expected_name]
    if isinstance(json.loads(payload)["arguments"], dict):
        assert json.loads(args[0]) == expected_args


@pytest.mark.parametrize(
    "payload",
    [
        '{"arguments": {"name": "Alice"}}',
        '{"name": {"name": "Alice"}, "arguments": {}}',
        '[{"name": "Alice", "arguments": {}}]',
    ],
    ids=["missing_outer_name", "non_string_outer_name", "root_array"],
)
@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
def test_nested_name_without_valid_outer_name_is_ignored(
    mock_request, payload, chunk_size
):
    text = f"<tool_call>{payload}</tool_call>"
    tokenizer = make_mock_tokenizer(_VOCAB)

    non_stream = ParserEngine(
        tokenizer, parser_engine_config=_hermes_config()
    ).extract_tool_calls(text, mock_request)
    assert non_stream.tools_called is False
    assert non_stream.tool_calls == []

    stream_parser = ParserEngine(
        tokenizer, parser_engine_config=_hermes_config(with_arg_converter=True)
    )
    names, _ = _stream_deltas(stream_parser, mock_request, text, chunk_size)
    assert names == []


@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
def test_granite_and_ripple_ignore_nested_name(mock_request, chunk_size):
    tokenizer = make_mock_tokenizer(_VOCAB)
    payload = '{"arguments": {"name": "Alice"}, "name": "create_contact"}'

    granite_text = f"{GRANITE_TOOL_START}[{payload}]"
    granite_non_stream = GraniteParser(tokenizer).extract_tool_calls(
        granite_text, mock_request
    )
    assert granite_non_stream.tools_called is True
    assert granite_non_stream.tool_calls[0].function.name == "create_contact"
    assert json.loads(granite_non_stream.tool_calls[0].function.arguments) == {
        "name": "Alice"
    }
    g_names, g_args = _stream_deltas(
        GraniteParser(tokenizer), mock_request, granite_text, chunk_size
    )
    assert g_names == ["create_contact"]
    assert json.loads(g_args[0]) == {"name": "Alice"}

    ripple_text = f"<tool_call>\n{payload}\n</tool_call>"
    ripple_non_stream = RippleParser(tokenizer).extract_tool_calls(
        ripple_text, mock_request
    )
    assert ripple_non_stream.tools_called is True
    assert ripple_non_stream.tool_calls[0].function.name == "create_contact"
    assert json.loads(ripple_non_stream.tool_calls[0].function.arguments) == {
        "name": "Alice"
    }
    r_names, r_args = _stream_deltas(
        RippleParser(tokenizer), mock_request, ripple_text, chunk_size
    )
    assert r_names == ["create_contact"]
    assert json.loads(r_args[0]) == {"name": "Alice"}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"name": "create_contact"}', "create_contact"),
        (
            '{"arguments": {"name": "Alice"}, "name": "create_contact"}',
            "create_contact",
        ),
        ('{"name": "", "name": "late"}', "late"),
        ('{"name": null, "name": "late"}', "late"),
        ('{"\\u006eame": "escaped_key"}', "escaped_key"),
        ('{"name": "a\\"b\\\\c"}', 'a"b\\c'),
        ('{"name" 1, "name": "recovered"}', "recovered"),
        ('{"arguments": {"name": "Alice"}}', None),
        ('[{"name": "Alice"}]', None),
    ],
)
def test_json_string_member_scan_chunk_invariant(raw, expected):
    full = JsonStringMemberScan("name")
    full.feed(raw)
    assert full.value == expected

    char_by_char = JsonStringMemberScan("name")
    for ch in raw:
        char_by_char.feed(ch)
    assert char_by_char.value == expected


def test_scan_top_level_name_scans_each_char_once(monkeypatch):
    chars_fed = 0
    orig_feed = JsonStringMemberScan.feed

    def counting_feed(self, text: str) -> None:
        nonlocal chars_fed
        chars_fed += len(text)
        orig_feed(self, text)

    monkeypatch.setattr(JsonStringMemberScan, "feed", counting_feed)

    slot = ToolCallSlot()
    slot.append_args('{"arguments": {"name": "Alice", "body": "')
    assert slot.scan_top_level_name() is None
    chunk = "lorem ipsum " * 10
    for _ in range(200):
        slot.append_args(chunk)
        assert slot.scan_top_level_name() is None
    slot.append_args('"}, "name": "create_contact"}')
    assert slot.scan_top_level_name() == "create_contact"
    assert slot._json_name == "create_contact"
    # Each character in the accumulated args is fed to the scanner at most once.
    assert chars_fed == len(slot.args)
    # Subsequent calls short-circuit without re-feeding.
    slot.append_args(" trailing")
    assert slot.scan_top_level_name() == "create_contact"
    assert chars_fed < len(slot.args)
