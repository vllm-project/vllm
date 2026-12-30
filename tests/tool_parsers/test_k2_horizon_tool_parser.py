# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from unittest.mock import MagicMock

import pytest

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.parser_manager import ParserManager
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.k2_horizon_tool_parser import K2HorizonToolParser

pytestmark = pytest.mark.skip_global_cleanup

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "enabled": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ping",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


@pytest.fixture
def tokenizer():
    tokenizer = MagicMock()
    tokenizer.get_vocab.return_value = {}
    return tokenizer


def _request(
    tool_format: str | None = None,
    tool_choice="auto",
) -> ChatCompletionRequest:
    chat_template_kwargs = (
        {"tool_call_format": tool_format} if tool_format is not None else None
    )
    return ChatCompletionRequest(
        model="k2-horizon",
        messages=[{"role": "user", "content": "test"}],
        tools=TOOLS,
        tool_choice=tool_choice,
        chat_template_kwargs=chat_template_kwargs,
    )


def _group(*calls: str, prefix: str = "", suffix: str = "") -> str:
    return prefix + "<ifm|tool_calls>" + "\n".join(calls) + "</ifm|tool_calls>" + suffix


def _json_call(name: str, arguments: dict) -> str:
    payload = json.dumps({"name": name, "arguments": arguments})
    return f"<ifm|tool_call>{payload}</ifm|tool_call>"


def _xml_call(
    name: str,
    arguments: list[tuple[str, str]],
    *,
    typed: bool = False,
) -> str:
    parts = [f"<ifm|tool_call>{name}"]
    for key, value in arguments:
        parts.append(f"<ifm|arg_key>{key}</ifm|arg_key>")
        if typed:
            arg_type = "integer" if key == "limit" else "string"
            parts.append(f"<ifm|arg_type>{arg_type}</ifm|arg_type>")
        parts.append(f"<ifm|arg_value>{value}</ifm|arg_value>")
    parts.append("</ifm|tool_call>")
    return "".join(parts)


def _collect_stream(
    parser: K2HorizonToolParser,
    request: ChatCompletionRequest,
    output: str,
) -> tuple[str, list[tuple[str, dict]]]:
    messages: list[DeltaMessage | None] = []
    for char in output:
        messages.append(
            parser.extract_tool_calls_streaming(
                previous_text="",
                current_text="",
                delta_text=char,
                previous_token_ids=[],
                current_token_ids=[],
                delta_token_ids=[],
                request=request,
            )
        )
    messages.append(parser.finish_streaming())

    content: list[str] = []
    calls: list[tuple[str, dict]] = []
    for message in messages:
        if message is None:
            continue
        if message.content is not None:
            content.append(message.content)
        for tool_call in message.tool_calls:
            assert tool_call.function is not None
            assert tool_call.function.name is not None
            assert tool_call.function.arguments is not None
            calls.append(
                (
                    tool_call.function.name,
                    json.loads(tool_call.function.arguments),
                )
            )
    return "".join(content), calls


def test_xml_default_parses_multiple_calls_and_coerces_schema(tokenizer):
    parser = K2HorizonToolParser(tokenizer, _request().tools)
    output = _group(
        _xml_call("lookup", [("query", "123"), ("limit", "3")]),
        _xml_call("ping", []),
        prefix="Before ",
        suffix=" after.",
    )

    result = parser.extract_tool_calls(output, _request())

    assert parser.tool_format == "xml"
    assert result.tools_called
    assert result.content == "Before  after."
    assert [call.function.name for call in result.tool_calls] == ["lookup", "ping"]
    assert json.loads(result.tool_calls[0].function.arguments) == {
        "query": "123",
        "limit": 3,
    }


@pytest.mark.parametrize(
    ("tool_format", "call", "expected"),
    [
        ("json", _json_call("lookup", {"limit": "2"}), {"limit": 2}),
        (
            "xml_typed",
            _xml_call("lookup", [("query", "weather"), ("limit", "2")], typed=True),
            {"query": "weather", "limit": 2},
        ),
    ],
)
def test_request_level_format_overrides(tokenizer, tool_format, call, expected):
    request = _request(tool_format)
    parser = K2HorizonToolParser(tokenizer, request.tools)

    result = parser.extract_tool_calls(_group(call), request)

    assert result.tools_called
    assert json.loads(result.tool_calls[0].function.arguments) == expected


@pytest.mark.parametrize("tool_format", ["json", "xml"])
@pytest.mark.parametrize("streaming", [False, True])
def test_number_schema_preserves_large_integer(tokenizer, tool_format, streaming):
    request = _request(tool_format).model_copy(deep=True)
    assert request.tools is not None
    parameters = request.tools[0].function.parameters
    assert parameters is not None
    parameters["properties"]["limit"] = {"type": "number"}
    parser = K2HorizonToolParser(tokenizer, request.tools)
    value = 2**63 - 1
    output = _group(
        _json_call("lookup", {"limit": value})
        if tool_format == "json"
        else _xml_call("lookup", [("limit", str(value))])
    )

    if streaming:
        content, calls = _collect_stream(parser, request, output)
        assert content == ""
        assert calls == [("lookup", {"limit": value})]
    else:
        result = parser.extract_tool_calls(output, request)
        assert result.tools_called
        assert json.loads(result.tool_calls[0].function.arguments) == {"limit": value}


@pytest.mark.parametrize(
    "tool_format",
    ["yaml", "python", "xml_untyped", "", None, 1],
)
def test_invalid_request_format_rejected_before_generation(tokenizer, tool_format):
    parser = K2HorizonToolParser(tokenizer, _request().tools)
    request = _request().model_copy(
        update={"chat_template_kwargs": {"tool_call_format": tool_format}}
    )

    with pytest.raises(ValueError, match="Unsupported tool_call_format"):
        parser.adjust_request(request)


@pytest.mark.parametrize(
    ("tool_request", "call"),
    [
        (_request(), _json_call("ping", {})),
        (_request("json"), _xml_call("ping", [])),
        (_request("xml"), _xml_call("lookup", [("query", "x")], typed=True)),
        (_request("xml_typed"), _xml_call("lookup", [("query", "x")])),
    ],
)
def test_mismatched_formats_fail_closed(tokenizer, tool_request, call):
    parser = K2HorizonToolParser(tokenizer, tool_request.tools)
    output = _group(call)

    result = parser.extract_tool_calls(output, tool_request)

    assert not result.tools_called
    assert result.content == output


@pytest.mark.parametrize(
    "tool_choice",
    [
        "auto",
        "required",
        {"type": "function", "function": {"name": "lookup"}},
    ],
)
def test_auto_required_and_named_use_ifm_parser(tokenizer, tool_choice):
    request = _request("json", tool_choice)
    parser_cls = ParserManager.get_parser(
        tool_parser_name="k2_horizon",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    parser = parser_cls(tokenizer, request.tools)

    assert parser.adjust_request(request) is request
    assert request.structured_outputs is None
    _, content, tool_calls = parser.parse(
        _group(_json_call("lookup", {"enabled": "true"})),
        request,
        enable_auto_tools=True,
    )

    assert content is None
    assert tool_calls is not None
    assert json.loads(tool_calls[0].arguments) == {"enabled": True}


def test_unknown_or_wrong_named_tool_fails_closed(tokenizer):
    named_request = _request(
        "json", {"type": "function", "function": {"name": "lookup"}}
    )
    parser = K2HorizonToolParser(tokenizer, named_request.tools)

    unknown = parser.extract_tool_calls(
        _group(_json_call("missing", {})), _request("json")
    )
    wrong_named = parser.extract_tool_calls(
        _group(_json_call("ping", {})), named_request
    )

    assert not unknown.tools_called
    assert not wrong_named.tools_called


@pytest.mark.parametrize(
    "output",
    [
        "<ifm|tool_calls><ifm|tool_call>ping",
        "<ifm|tool_calls><ifm|tool_call>ping</ifm|tool_call>",
        _group("junk"),
    ],
)
def test_malformed_and_incomplete_input_is_content(tokenizer, output):
    request = _request()
    parser = K2HorizonToolParser(tokenizer, request.tools)

    result = parser.extract_tool_calls(output, request)

    assert not result.tools_called
    assert result.content == output


@pytest.mark.parametrize(
    ("tool_request", "call", "expected"),
    [
        (_request(), _xml_call("lookup", [("limit", "2")]), {"limit": 2}),
        (_request("json"), _json_call("lookup", {"limit": "2"}), {"limit": 2}),
        (
            _request("xml_typed"),
            _xml_call("lookup", [("limit", "2")], typed=True),
            {"limit": 2},
        ),
    ],
)
def test_character_split_streaming(tokenizer, tool_request, call, expected):
    parser = K2HorizonToolParser(tokenizer, tool_request.tools)
    output = _group(call, prefix="Before", suffix="after")

    content, calls = _collect_stream(parser, tool_request, output)

    assert content == "Beforeafter"
    assert calls == [("lookup", expected)]


def test_streaming_flushes_incomplete_markup_as_content(tokenizer):
    request = _request()
    parser = K2HorizonToolParser(tokenizer, request.tools)
    output = "Before<ifm|tool_calls><ifm|tool_call>ping"

    content, calls = _collect_stream(parser, request, output)

    assert content == output
    assert calls == []


def test_whitespace_only_surrounding_content_is_not_preserved(tokenizer):
    request = _request()
    parser = K2HorizonToolParser(tokenizer, request.tools)

    result = parser.extract_tool_calls(
        _group(_xml_call("ping", []), prefix=" \n", suffix="\t "), request
    )

    assert result.tools_called
    assert result.content is None


def test_tool_parser_registered():
    assert ToolParserManager.get_tool_parser("k2_horizon") is K2HorizonToolParser
    assert K2HorizonToolParser.supports_required_and_named is False


def test_named_tool_resolves_custom_choice():
    # Custom tools ride the function shim; a ToolChoiceCustom must resolve to
    # its name like ToolChoiceFunction does.
    request = ResponsesRequest(
        input="hi",
        tools=[{"type": "custom", "name": "emit_command"}],
        tool_choice={"type": "custom", "name": "emit_command"},
    )
    assert K2HorizonToolParser._named_tool(request) == "emit_command"


WRITE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "text": {"type": "string"},
                },
            },
        },
    },
]


def _write_request(tool_format: str | None = None) -> ChatCompletionRequest:
    chat_template_kwargs = (
        {"tool_call_format": tool_format} if tool_format is not None else None
    )
    return ChatCompletionRequest(
        model="k2-horizon",
        messages=[{"role": "user", "content": "test"}],
        tools=WRITE_TOOLS,
        tool_choice="auto",
        chat_template_kwargs=chat_template_kwargs,
    )


def _write_call(tool_format: str | None, path: str, text: str) -> str:
    if tool_format == "json":
        return _json_call("write_file", {"path": path, "text": text})
    return _xml_call(
        "write_file",
        [("path", path), ("text", text)],
        typed=tool_format == "xml_typed",
    )


@pytest.mark.parametrize("tool_format", [None, "xml_typed", "json"])
@pytest.mark.parametrize(
    "text",
    [
        "the tool call ends with </ifm|tool_call>, so stop",
        "the group ends with </ifm|tool_calls>",
        'say "hi" </ifm|tool_call> and </ifm|tool_calls>',
    ],
)
def test_literal_closing_tags_in_argument_value(tokenizer, tool_format, text):
    request = _write_request(tool_format)
    output = _group(_write_call(tool_format, "notes.txt", text), prefix="Saving. ")
    expected = {"path": "notes.txt", "text": text}

    result = K2HorizonToolParser(tokenizer, request.tools).extract_tool_calls(
        output, request
    )
    assert result.tools_called
    assert [json.loads(c.function.arguments) for c in result.tool_calls] == [expected]
    assert result.content == "Saving. "

    content, calls = _collect_stream(
        K2HorizonToolParser(tokenizer, request.tools), request, output
    )
    assert calls == [("write_file", expected)]
    assert content == "Saving. "


@pytest.mark.parametrize("tool_format", [None, "json"])
def test_literal_closing_tag_in_first_of_parallel_calls(tokenizer, tool_format):
    request = _write_request(tool_format)
    output = _group(
        _write_call(tool_format, "a.txt", "</ifm|tool_call>"),
        _write_call(tool_format, "b.txt", "plain"),
    )
    expected = [
        ("write_file", {"path": "a.txt", "text": "</ifm|tool_call>"}),
        ("write_file", {"path": "b.txt", "text": "plain"}),
    ]

    result = K2HorizonToolParser(tokenizer, request.tools).extract_tool_calls(
        output, request
    )
    assert result.tools_called
    assert [
        (c.function.name, json.loads(c.function.arguments)) for c in result.tool_calls
    ] == expected

    content, calls = _collect_stream(
        K2HorizonToolParser(tokenizer, request.tools), request, output
    )
    assert calls == expected
    assert content == ""


@pytest.mark.parametrize("tool_format", [None, "xml_typed"])
@pytest.mark.parametrize("streaming", [False, True])
def test_missing_arg_value_close_before_next_call_is_content(
    tokenizer, tool_format, streaming
):
    # Reported on #77514: a call whose <ifm|arg_value> never closes, followed
    # by another call, used to come back as one merged call with the second
    # call's markup inside the first call's argument. Fail closed instead.
    request = _write_request(tool_format)
    output = _group(
        "<ifm|tool_call>write_file\n"
        "<ifm|arg_key>path</ifm|arg_key>\n"
        "<ifm|arg_value>a</ifm|arg_value>\n"
        "<ifm|arg_key>text</ifm|arg_key>\n"
        "<ifm|arg_value>one\n"
        "</ifm|tool_call>\n"
        "<ifm|tool_call>run\n"
        "<ifm|arg_key>command</ifm|arg_key>\n"
        "<ifm|arg_value>ls</ifm|arg_value>\n"
        "</ifm|tool_call>"
    )
    parser = K2HorizonToolParser(tokenizer, request.tools)

    if streaming:
        content, calls = _collect_stream(parser, request, output)
        assert content == output
        assert calls == []
    else:
        result = parser.extract_tool_calls(output, request)
        assert not result.tools_called
        assert result.content == output


@pytest.mark.parametrize("tool_format", [None, "xml_typed"])
@pytest.mark.parametrize("streaming", [False, True])
def test_tool_call_start_tag_in_argument_value_is_content(
    tokenizer, tool_format, streaming
):
    # Without escape syntax, a closed value containing <ifm|tool_call> is the
    # same text as a call missing its </ifm|arg_value> before the next call,
    # so the XML formats treat it as malformed. Literal closing tags inside
    # a closed value still parse, see test_literal_closing_tags_in_argument_value.
    request = _write_request(tool_format)
    output = _group(
        _write_call(tool_format, "notes.txt", "starts with <ifm|tool_call>")
    )
    parser = K2HorizonToolParser(tokenizer, request.tools)

    if streaming:
        content, calls = _collect_stream(parser, request, output)
        assert content == output
        assert calls == []
    else:
        result = parser.extract_tool_calls(output, request)
        assert not result.tools_called
        assert result.content == output


def test_json_missing_string_close_before_next_call_is_content(tokenizer):
    # The JSON format has no arg_value element: an unterminated string can
    # never be completed by the next call's markup, so the body fails to
    # decode and the group stays content.
    request = _write_request("json")
    output = _group(
        '<ifm|tool_call>{"name": "write_file", "arguments": '
        '{"path": "a", "text": "one'
        '<ifm|tool_call>{"name": "write_file", "arguments": '
        '{"path": "b"}}</ifm|tool_call>'
    )

    result = K2HorizonToolParser(tokenizer, request.tools).extract_tool_calls(
        output, request
    )

    assert not result.tools_called
    assert result.content == output
