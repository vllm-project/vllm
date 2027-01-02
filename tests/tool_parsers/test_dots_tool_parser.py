# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Iterable
from unittest.mock import MagicMock

import pytest

from tests.tool_parsers.utils import get_function_delta
from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.dots_tool_parser import DotsToolParser


def _tool(name: str, properties: dict) -> ChatCompletionToolsParam:
    return ChatCompletionToolsParam(
        type="function",
        function={
            "name": name,
            "description": "test tool",
            "parameters": {"type": "object", "properties": properties},
        },
    )


def _request(tools: list[ChatCompletionToolsParam]) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        tools=tools,
        tool_choice="auto",
    )


def _stream(
    parser: DotsToolParser,
    chunks: Iterable[str],
    request: ChatCompletionRequest,
) -> list[DeltaMessage]:
    previous_text = ""
    messages: list[DeltaMessage] = []
    for chunk in chunks:
        current_text = previous_text + chunk
        delta = parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            chunk,
            [],
            [],
            [],
            request,
        )
        if delta is not None:
            messages.append(delta)
        previous_text = current_text
    return messages


@pytest.fixture
def parser() -> DotsToolParser:
    return DotsToolParser(MagicMock())


def test_registered_in_tool_parser_manager() -> None:
    assert ToolParserManager.get_tool_parser("dots") is DotsToolParser


def test_non_stream_xml_converts_schema_types_and_resolves_ref(
    parser: DotsToolParser,
) -> None:
    tool = ChatCompletionToolsParam(
        type="function",
        function={
            "name": "set_location",
            "description": "Set location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"$ref": "#/$defs/Location"},
                    "days": {"type": "integer"},
                    "include_weather": {"type": "boolean"},
                },
                "$defs": {
                    "Location": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    }
                },
            },
        },
    )
    request = _request([tool])
    text = (
        "ok<dots_function_call>"
        '<invoke name="set_location">'
        '<parameter name="location">{"city": "Shanghai"}</parameter>'
        '<parameter name="days">3</parameter>'
        '<parameter name="include_weather">true</parameter>'
        "</invoke>"
        "</dots_function_call>"
    )

    result = parser.extract_tool_calls(text, request)

    assert result.content == "ok"
    assert result.tools_called
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].function.name == "set_location"
    assert json.loads(result.tool_calls[0].function.arguments) == {
        "location": {"city": "Shanghai"},
        "days": 3,
        "include_weather": True,
    }


def test_non_stream_supports_multiple_invokes_and_json_fallback(
    parser: DotsToolParser,
) -> None:
    tools = [
        _tool("search", {"query": {"type": "string"}}),
        _tool("open", {"id": {"type": "integer"}}),
    ]
    request = _request(tools)
    text = (
        "<dots_function_call>"
        '<invoke name="search"><parameter name="query">chairs</parameter></invoke>'
        '<invoke name="open"><parameter name="id">7</parameter></invoke>'
        "</dots_function_call>"
        '<dots_function_call>{"name":"search","arguments":{"query":"tables"}}'
        "</dots_function_call>"
    )

    result = parser.extract_tool_calls(text, request)

    assert [call.function.name for call in result.tool_calls] == [
        "search",
        "open",
        "search",
    ]
    assert [json.loads(call.function.arguments) for call in result.tool_calls] == [
        {"query": "chairs"},
        {"id": 7},
        {"query": "tables"},
    ]


def test_non_stream_unknown_tool_is_left_as_content(parser: DotsToolParser) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])
    text = (
        "<dots_function_call>"
        '<invoke name="ghost"><parameter name="query">chairs</parameter></invoke>'
        "</dots_function_call>"
    )

    result = parser.extract_tool_calls(text, request)

    assert not result.tools_called
    assert result.tool_calls == []
    assert result.content == text


def test_streaming_buffers_partial_marker_and_emits_all_complete_calls(
    parser: DotsToolParser,
) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])
    chunks = [
        "visible<dots_func",
        (
            "tion_call>"
            '<invoke name="search"><parameter name="query">chairs</parameter></invoke>'
            "</dots_function_call>"
            "<dots_function_call>"
            '<invoke name="search"><parameter name="query">tables</parameter></invoke>'
            "</dots_function_call>"
        ),
    ]

    messages = _stream(parser, chunks, request)

    assert "".join(message.content or "" for message in messages) == "visible"
    calls = [call for message in messages for call in message.tool_calls]
    assert [call.index for call in calls] == [0, 1]
    assert [json.loads(get_function_delta(call).arguments or "") for call in calls] == [
        {"query": "chairs"},
        {"query": "tables"},
    ]


def test_streaming_filters_unknown_tools_and_surfaces_content(
    parser: DotsToolParser,
) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])
    text = (
        "<dots_function_call>"
        '<invoke name="ghost"><parameter name="query">chairs</parameter></invoke>'
        "</dots_function_call>"
    )

    messages = _stream(parser, [text], request)

    assert len(messages) == 1
    assert messages[0].tool_calls == []
    assert "ghost" in (messages[0].content or "")
    assert parser._buffer == ""


def test_streaming_malformed_block_does_not_block_later_valid_call(
    parser: DotsToolParser,
) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])
    messages = _stream(
        parser,
        [
            "<dots_function_call>garbage</dots_function_call>",
            (
                "<dots_function_call>"
                '<invoke name="search">'
                '<parameter name="query">chairs</parameter>'
                "</invoke></dots_function_call>"
            ),
        ],
        request,
    )

    assert messages[0].content == "garbage"
    assert messages[0].tool_calls == []
    assert messages[1].tool_calls[0].function is not None
    assert messages[1].tool_calls[0].function.name == "search"


def test_streaming_strips_stray_end_marker(parser: DotsToolParser) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])
    messages = _stream(parser, ["some text </dots_function_call>"], request)

    assert len(messages) == 1
    assert messages[0].content == "some text "
    assert messages[0].tool_calls == []


def test_streaming_flushes_partial_opening_marker_at_eof(
    parser: DotsToolParser,
) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])

    messages = _stream(parser, ["answer <dots_func"], request)

    assert messages[0].content == "answer "
    assert parser.flush_pending_normal_text() == "<dots_func"
    assert parser.flush_pending_normal_text() == ""


def test_streaming_emits_complete_json_before_end_marker_without_duplication(
    parser: DotsToolParser,
) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])

    messages = _stream(
        parser,
        [
            "<dots_function_call>",
            '{"name":"search","arguments":{"query":"chairs"}}',
            "</dots_function_call>",
        ],
        request,
    )

    calls = [call for message in messages for call in message.tool_calls]
    assert [get_function_delta(call).name for call in calls] == ["search", None]
    assert "".join(get_function_delta(call).arguments or "" for call in calls) == (
        '{"query": "chairs"}'
    )
    assert messages[-1].tool_calls == calls


def _collect_stream(
    chunks: Iterable[str],
    request: ChatCompletionRequest,
) -> tuple[str, list[tuple[str, dict]], str]:
    stream_parser = DotsToolParser(MagicMock())
    messages = _stream(stream_parser, chunks, request)
    content = "".join(m.content or "" for m in messages)
    assembled: dict[int, tuple[str, list[str]]] = {}
    for message in messages:
        for call in message.tool_calls:
            fn = get_function_delta(call)
            if call.index not in assembled:
                assembled[call.index] = (fn.name or "", [])
            else:
                assert not fn.name
            if fn.arguments:
                assembled[call.index][1].append(fn.arguments)
    calls = [
        (name, json.loads("".join(parts)))
        for _, (name, parts) in sorted(assembled.items())
    ]
    return content, calls, stream_parser._buffer


@pytest.mark.parametrize(
    "query",
    [
        "prefix </dots_function_call> suffix",
        "}} </dots_function_call> suffix",
        'quote " and slash \\ </dots_function_call> end\\',
        'a </dots_function_call><dots_function_call>{"name":"x"} b',
    ],
)
def test_nested_end_token_in_json_argument(parser: DotsToolParser, query: str) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])
    payload = json.dumps({"name": "search", "arguments": {"query": query}})
    text = f"<dots_function_call>\n{payload}\n</dots_function_call>\nDone."

    result = parser.extract_tool_calls(text, request)
    assert result.tools_called
    assert result.content is None
    assert [
        (c.function.name, json.loads(c.function.arguments)) for c in result.tool_calls
    ] == [("search", {"query": query})]

    split_at = text.index("</dots_function_call>") + len("</dots_function_call>")
    stream_parser = DotsToolParser(MagicMock())
    assert _stream(stream_parser, [text[:split_at]], request) == []

    for chunks in ([text], [text[:split_at], text[split_at:]], list(text)):
        content, calls, buf = _collect_stream(chunks, request)
        assert calls == [("search", {"query": query})]
        assert content == "\nDone."
        assert buf == ""


def test_streaming_complete_json_with_nested_end_token_before_close(
    parser: DotsToolParser,
) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])
    query = "prefix </dots_function_call> suffix"
    payload = json.dumps({"name": "search", "arguments": {"query": query}})

    early_msgs = _stream(parser, ["<dots_function_call>", payload], request)
    early_calls = [call for message in early_msgs for call in message.tool_calls]
    assert [get_function_delta(call).name for call in early_calls] == ["search", None]
    assert "".join(
        get_function_delta(call).arguments or "" for call in early_calls
    ) == json.dumps({"query": query})
    assert "".join(message.content or "" for message in early_msgs) == ""

    prev = f"<dots_function_call>{payload}"
    close_delta = parser.extract_tool_calls_streaming(
        prev,
        f"{prev}</dots_function_call>",
        "</dots_function_call>",
        [],
        [],
        [],
        request,
    )
    assert close_delta is None
    assert parser._buffer == ""

    # Already-emitted JSON without a closing tag must not duplicate text at EOF.
    eof_parser = DotsToolParser(MagicMock())
    _stream(eof_parser, ["<dots_function_call>", payload], request)
    assert eof_parser.flush_pending_normal_text() == ""


@pytest.mark.parametrize(
    "nested_value",
    [
        "prefix </dots_function_call> suffix",
        "a </dots_function_call><dots_function_call> b",
        'a </dots_function_call> then <invoke name="demo"/> b',
        'a </dots_function_call> then <parameter name="demo"> b',
        (
            "a </dots_function_call><dots_function_call>"
            '{"name":"search","arguments":{"query":"example"}}'
            "</dots_function_call> b"
        ),
    ],
)
def test_nested_end_token_in_xml_multi_invoke(
    parser: DotsToolParser, nested_value: str
) -> None:
    tools = [
        _tool("search", {"query": {"type": "string"}}),
        _tool("open", {"text": {"type": "string"}}),
    ]
    request = _request(tools)
    text = (
        "<dots_function_call>"
        '<invoke name="search"><parameter name="query">chairs</parameter></invoke>'
        '<invoke name="open">'
        f'<parameter name="text">{nested_value}</parameter>'
        "</invoke>"
        "</dots_function_call>Done."
    )
    expected = [("search", {"query": "chairs"}), ("open", {"text": nested_value})]

    result = parser.extract_tool_calls(text, request)
    assert [
        (c.function.name, json.loads(c.function.arguments)) for c in result.tool_calls
    ] == expected

    split_at = text.index("</dots_function_call>") + len("</dots_function_call>")
    stream_parser = DotsToolParser(MagicMock())
    assert _stream(stream_parser, [text[:split_at]], request) == []

    for chunks in ([text], [text[:split_at], text[split_at:]], list(text)):
        content, calls, buf = _collect_stream(chunks, request)
        assert calls == expected
        assert content == "Done."
        assert buf == ""


@pytest.mark.parametrize(
    ("first_body", "second_body", "expected_calls", "expected_content"),
    [
        (
            '{"name":"search","arguments":{"query":"x"}',
            '{"name":"search","arguments":{"query":"ok"}}',
            [("search", {"query": "ok"})],
            '{"name":"search","arguments":{"query":"x"}tail',
        ),
        (
            '{"name":"bad","arguments":{"query":"unclosed\n}',
            '{"name":"search","arguments":{"query":"ok"}}',
            [("search", {"query": "ok"})],
            '{"name":"bad","arguments":{"query":"unclosed\n}tail',
        ),
        (
            '{"name":"search","arguments":{"query":"oops',
            '{"name":"search","arguments":{"query":"ok"}}',
            [("search", {"query": "ok"})],
            '{"name":"search","arguments":{"query":"oopstail',
        ),
        (
            '{"name":"search","arguments":{"query":"oops',
            '<invoke name="open"><parameter name="text">ok</parameter></invoke>',
            [("open", {"text": "ok"})],
            '{"name":"search","arguments":{"query":"oopstail',
        ),
        (
            '<invoke name="search"><parameter name="query">oops',
            '<invoke name="open"><parameter name="text">ok</parameter></invoke>',
            [("open", {"text": "ok"})],
            '<invoke name="search"><parameter name="query">oopstail',
        ),
        (
            '<invoke name="search"><parameter name="query">oops',
            '<invoke name="ping"></invoke>',
            [("ping", {})],
            '<invoke name="search"><parameter name="query">oopstail',
        ),
        # Existing _invoke_regex still parses closed invokes without closed parameters.
        (
            '<invoke name="search"><parameter name="query">oops</invoke>',
            '{"name":"search","arguments":{"query":"ok"}}',
            [("search", {}), ("search", {"query": "ok"})],
            "tail",
        ),
        (
            '<invoke name="search"><parameter name="query"/></invoke>',
            '{"name":"search","arguments":{"query":"ok"}}',
            [("search", {}), ("search", {"query": "ok"})],
            "tail",
        ),
    ],
)
def test_malformed_block_recovers_later_valid_call(
    parser: DotsToolParser,
    first_body: str,
    second_body: str,
    expected_calls: list[tuple[str, dict]],
    expected_content: str,
) -> None:
    request = _request(
        [
            _tool("search", {"query": {"type": "string"}}),
            _tool("open", {"text": {"type": "string"}}),
            _tool("ping", {}),
        ]
    )
    first_block = f"<dots_function_call>{first_body}</dots_function_call>"
    valid = f"<dots_function_call>{second_body}</dots_function_call>tail"

    result = parser.extract_tool_calls(first_block + valid, request)
    assert [
        (c.function.name, json.loads(c.function.arguments)) for c in result.tool_calls
    ] == expected_calls

    for chunks in (
        [first_block + valid],
        [first_block, valid],
        list(first_block + valid),
    ):
        content, calls, buf = _collect_stream(chunks, request)
        assert calls == expected_calls
        assert content == expected_content
        assert buf == ""


@pytest.mark.parametrize(
    "fallback_body",
    [
        '{"name":"ghost","arguments":{"query":"a </dots_function_call> b"}}',
        '{"name":"search","arguments":{"query":"a </dots_function_call> b",}}',
        '{"name":"search","arguments":{"query":"a </dots_function_call> b"',
    ],
)
def test_streaming_fallback_preserves_nested_end_token(
    fallback_body: str,
) -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])
    text = f"<dots_function_call>{fallback_body}</dots_function_call>Done."

    for chunks in ([text], list(text)):
        content, calls, buf = _collect_stream(chunks, request)
        assert calls == []
        assert content == f"{fallback_body}Done."
        assert buf == ""


def test_streaming_strips_split_stray_end_marker_and_flushes_eof() -> None:
    request = _request([_tool("search", {"query": {"type": "string"}})])

    content, calls, buf = _collect_stream(
        ["some text </", "dots_function_call>"], request
    )
    assert calls == []
    assert content == "some text "
    assert buf == ""

    before_call = (
        "before </dots_function_call>"
        '<dots_function_call>{"name":"search","arguments":{"query":"ok"}}'
        "</dots_function_call>"
    )
    content, calls, buf = _collect_stream([before_call], request)
    assert calls == [("search", {"query": "ok"})]
    assert content == "before "
    assert buf == ""

    eof_parser = DotsToolParser(MagicMock())
    msgs = _stream(eof_parser, ["answer </dots_func"], request)
    assert "".join(m.content or "" for m in msgs) == "answer "
    assert eof_parser.flush_pending_normal_text() == "</dots_func"
    assert eof_parser.flush_pending_normal_text() == ""

    pending_malformed = (
        '<dots_function_call>{"name":"search","arguments":{"query":"oops'
        "</dots_function_call>"
    )
    malformed_parser = DotsToolParser(MagicMock())
    assert _stream(malformed_parser, [pending_malformed], request) == []
    assert malformed_parser.flush_pending_normal_text() == pending_malformed
    assert malformed_parser.flush_pending_normal_text() == ""
