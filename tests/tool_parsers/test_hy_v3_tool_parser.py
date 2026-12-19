# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Tests for the HYV3 tool call parser."""

import json
from unittest.mock import Mock

import pytest

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
)
from vllm.tokenizers import get_tokenizer
from vllm.tool_parsers.hy_v3_tool_parser import HYV3ToolParser

parser_name = "hy_v3"
MODEL = "tencent/Hy3-preview"


@pytest.fixture(scope="module")
def hy_v3_tokenizer():
    return get_tokenizer(tokenizer_name=MODEL)


@pytest.fixture
def hy_v3_tool_parser(hy_v3_tokenizer):
    return HYV3ToolParser(hy_v3_tokenizer)


@pytest.fixture
def mock_request() -> ChatCompletionRequest:
    request = Mock(spec=ChatCompletionRequest)
    request.tools = [
        ChatCompletionToolsParam(
            function=FunctionDefinition(name="get_current_date", parameters={}),
        ),
        ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="get_weather",
                parameters={
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "date": {"type": "string"},
                    },
                },
            ),
        ),
    ]
    request.tool_choice = "auto"
    return request


class TestHYV3ExtractToolCalls:
    def test_no_tool_call(self, hy_v3_tool_parser, mock_request):
        out = "This is a plain response."
        r = hy_v3_tool_parser.extract_tool_calls(out, request=mock_request)
        assert not r.tools_called
        assert r.content == out

    def test_zero_arg_inline(self, hy_v3_tool_parser, mock_request):
        out = (
            "<tool_calls><tool_call>get_current_date<tool_sep></tool_call></tool_calls>"
        )
        r = hy_v3_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.tools_called
        assert r.tool_calls[0].function.name == "get_current_date"
        assert json.loads(r.tool_calls[0].function.arguments) == {}
        assert r.content is None

    def test_zero_arg_newline(self, hy_v3_tool_parser, mock_request):
        out = "<tool_calls>\n<tool_call>get_current_date<tool_sep>\n</tool_call>\n</tool_calls>"
        r = hy_v3_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.tools_called
        assert r.tool_calls[0].function.name == "get_current_date"

    def test_args_same_line(self, hy_v3_tool_parser, mock_request):
        out = (
            "<tool_calls><tool_call>get_weather<tool_sep><arg_key>city</arg_key><arg_value>Beijing"
            "</arg_value><arg_key>date</arg_key><arg_value>2026-03-30</arg_value></tool_call></tool_calls>"
        )
        r = hy_v3_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.tools_called
        assert json.loads(r.tool_calls[0].function.arguments) == {
            "city": "Beijing",
            "date": "2026-03-30",
        }

    def test_args_with_newlines(self, hy_v3_tool_parser, mock_request):
        out = (
            "<tool_calls>\n<tool_call>get_weather<tool_sep>\n<arg_key>city</arg_key>\n<arg_value>Beijing"
            "</arg_value>\n<arg_key>date</arg_key>\n<arg_value>2026-03-30</arg_value>\n</tool_call>\n</tool_calls>"
        )
        r = hy_v3_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.tools_called
        assert json.loads(r.tool_calls[0].function.arguments) == {
            "city": "Beijing",
            "date": "2026-03-30",
        }

    def test_content_before(self, hy_v3_tool_parser, mock_request):
        out = "Checking.<tool_calls>\n<tool_call>get_current_date<tool_sep>\n</tool_call>\n</tool_calls>"
        r = hy_v3_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.tools_called
        assert r.content == "Checking."

    def test_multiple(self, hy_v3_tool_parser, mock_request):
        out = (
            "<tool_calls>\n<tool_call>get_weather<tool_sep>\n<arg_key>city</arg_key>\n<arg_value>Beijing"
            "</arg_value>\n<arg_key>date</arg_key>\n<arg_value>2026-03-30</arg_value>\n</tool_call>\n"
            "<tool_call>get_weather<tool_sep>\n<arg_key>city</arg_key>\n<arg_value>Hangzhou</arg_value>\n"
            "<arg_key>date</arg_key>\n<arg_value>2026-03-30</arg_value>\n</tool_call>\n</tool_calls>"
        )
        r = hy_v3_tool_parser.extract_tool_calls(out, request=mock_request)
        assert len(r.tool_calls) == 2

    def test_empty_content_none(self, hy_v3_tool_parser, mock_request):
        out = "<tool_calls>\n<tool_call>get_current_date<tool_sep>\n</tool_call>\n</tool_calls>"
        r = hy_v3_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.content is None


def _simulate_streaming(
    parser: HYV3ToolParser,
    deltas: list[str],
    request: ChatCompletionRequest,
) -> list[DeltaMessage | None]:
    results: list[DeltaMessage | None] = []
    previous_text = ""
    previous_token_ids: list[int] = []
    vocab = parser.vocab
    for delta_text in deltas:
        current_text = previous_text + delta_text
        delta_token_ids = [tid for tok, tid in vocab.items() if tok in delta_text]
        current_token_ids = previous_token_ids + delta_token_ids
        result = parser.extract_tool_calls_streaming(
            previous_text=previous_text,
            current_text=current_text,
            delta_text=delta_text,
            previous_token_ids=previous_token_ids,
            current_token_ids=current_token_ids,
            delta_token_ids=delta_token_ids,
            request=request,
        )
        results.append(result)
        previous_text = current_text
        previous_token_ids = current_token_ids
    return results


def _collect_streaming_tool_calls(results: list[DeltaMessage | None]) -> list[dict]:
    tool_calls: dict[int, dict] = {}
    for result in results:
        if result is None or not result.tool_calls:
            continue
        for tc in result.tool_calls:
            idx = tc.index
            assert tc.function is not None
            if idx not in tool_calls:
                tool_calls[idx] = {
                    "name": tc.function.name or "",
                    "arguments": tc.function.arguments or "",
                }
            else:
                if tc.function.name:
                    tool_calls[idx]["name"] += tc.function.name
                if tc.function.arguments:
                    tool_calls[idx]["arguments"] += tc.function.arguments
    return [tool_calls[i] for i in sorted(tool_calls.keys())]


def _collect_streaming_content(results: list[DeltaMessage | None]) -> str:
    parts = []
    for result in results:
        if result is not None and result.content:
            parts.append(result.content)
    return "".join(parts)


class TestHYV3ExtractToolCallsStreaming:
    def test_no_tool_call_streaming(self, hy_v3_tool_parser, mock_request):
        deltas = ["This is ", "a plain ", "response."]
        results = _simulate_streaming(hy_v3_tool_parser, deltas, mock_request)
        content = _collect_streaming_content(results)
        assert content == "This is a plain response."
        assert len(_collect_streaming_tool_calls(results)) == 0

    def test_zero_arg_streaming(self, hy_v3_tool_parser, mock_request):
        deltas = [
            "<tool_calls>",
            "\n<tool_call>",
            "get_current_date",
            "<tool_sep>",
            "\n</tool_call>",
            "\n</tool_calls>",
        ]
        results = _simulate_streaming(hy_v3_tool_parser, deltas, mock_request)
        tc = _collect_streaming_tool_calls(results)
        assert len(tc) == 1
        assert tc[0]["name"] == "get_current_date"
        assert json.loads(tc[0]["arguments"]) == {}

    def test_args_streaming(self, hy_v3_tool_parser, mock_request):
        deltas = [
            "<tool_calls>",
            "\n<tool_call>",
            "get_weather",
            "<tool_sep>",
            "\n<arg_key>city</arg_key>",
            "\n<arg_value>Beijing</arg_value>",
            "\n<arg_key>date</arg_key>",
            "\n<arg_value>2026-03-30</arg_value>",
            "\n</tool_call>",
            "\n</tool_calls>",
        ]
        results = _simulate_streaming(hy_v3_tool_parser, deltas, mock_request)
        tc = _collect_streaming_tool_calls(results)
        assert len(tc) == 1 and tc[0]["name"] == "get_weather"
        assert json.loads(tc[0]["arguments"]) == {
            "city": "Beijing",
            "date": "2026-03-30",
        }

    def test_content_before_streaming(self, hy_v3_tool_parser, mock_request):
        deltas = [
            "Checking.",
            "<tool_calls>",
            "\n<tool_call>",
            "get_current_date",
            "<tool_sep>",
            "\n</tool_call>",
            "\n</tool_calls>",
        ]
        results = _simulate_streaming(hy_v3_tool_parser, deltas, mock_request)
        assert "Checking." in _collect_streaming_content(results)
        tc = _collect_streaming_tool_calls(results)
        assert len(tc) == 1 and tc[0]["name"] == "get_current_date"

    def test_multiple_streaming(self, hy_v3_tool_parser, mock_request):
        deltas = [
            "<tool_calls>",
            "\n<tool_call>",
            "get_weather",
            "<tool_sep>",
            "\n<arg_key>city</arg_key>",
            "\n<arg_value>Beijing</arg_value>",
            "\n<arg_key>date</arg_key>",
            "\n<arg_value>2026-03-30</arg_value>",
            "\n</tool_call>",
            "\n<tool_call>",
            "get_weather",
            "<tool_sep>",
            "\n<arg_key>city</arg_key>",
            "\n<arg_value>Hangzhou</arg_value>",
            "\n<arg_key>date</arg_key>",
            "\n<arg_value>2026-03-30</arg_value>",
            "\n</tool_call>",
            "\n</tool_calls>",
        ]
        results = _simulate_streaming(hy_v3_tool_parser, deltas, mock_request)
        tc = _collect_streaming_tool_calls(results)
        assert len(tc) == 2
        assert json.loads(tc[0]["arguments"])["city"] == "Beijing"
        assert json.loads(tc[1]["arguments"])["city"] == "Hangzhou"

    def test_all_in_one_delta_streaming(self, hy_v3_tool_parser, mock_request):
        out = "<tool_calls>\n<tool_call>get_current_date<tool_sep>\n</tool_call>\n</tool_calls>"
        results = _simulate_streaming(hy_v3_tool_parser, [out], mock_request)
        tc = _collect_streaming_tool_calls(results)
        assert len(tc) == 1 and tc[0]["name"] == "get_current_date"
        assert json.loads(tc[0]["arguments"]) == {}


def _malformed_properties_request(properties) -> ChatCompletionRequest:
    request = Mock(spec=ChatCompletionRequest)
    request.tools = [
        ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="get_weather",
                parameters={"type": "object", "properties": properties},
            ),
        ),
    ]
    request.tool_choice = "auto"
    return request


class TestHYV3MalformedProperties:
    """Non-dict tool properties must not crash the parser (#71015).

    Before the fix, a tool whose `parameters.properties` is not a JSON
    object raised `AttributeError` in `_get_arg_schema` on both parse
    paths, failing the request. The tool call must instead survive with
    its argument text uncoerced, as for a tool with no properties.
    """

    @pytest.mark.parametrize("properties", [[], None, "not-a-dict"])
    def test_extract_tool_calls(self, hy_v3_tool_parser, properties):
        request = _malformed_properties_request(properties)
        out = (
            "<tool_calls><tool_call>get_weather<tool_sep><arg_key>city</arg_key><arg_value>Beijing"
            "</arg_value><arg_key>date</arg_key><arg_value>2026-03-30</arg_value></tool_call></tool_calls>"
        )
        r = hy_v3_tool_parser.extract_tool_calls(out, request=request)
        assert r.tools_called
        assert r.tool_calls[0].function.name == "get_weather"
        assert json.loads(r.tool_calls[0].function.arguments) == {
            "city": "Beijing",
            "date": "2026-03-30",
        }

    @pytest.mark.parametrize("properties", [[], None, "not-a-dict"])
    def test_extract_tool_calls_streaming(self, hy_v3_tool_parser, properties):
        request = _malformed_properties_request(properties)
        deltas = [
            "<tool_calls>",
            "\n<tool_call>",
            "get_weather",
            "<tool_sep>",
            "\n<arg_key>city</arg_key>",
            "\n<arg_value>Beijing</arg_value>",
            "\n<arg_key>date</arg_key>",
            "\n<arg_value>2026-03-30</arg_value>",
            "\n</tool_call>",
            "\n</tool_calls>",
        ]
        results = _simulate_streaming(hy_v3_tool_parser, deltas, request)
        tc = _collect_streaming_tool_calls(results)
        assert len(tc) == 1 and tc[0]["name"] == "get_weather"
        assert json.loads(tc[0]["arguments"]) == {
            "city": "Beijing",
            "date": "2026-03-30",
        }


_SCHEMA_DEFS = {
    "Address": {"type": "object", "properties": {"city": {"type": "string"}}},
    "Count": {"type": "integer"},
    "Home": {"allOf": [{"$ref": "#/$defs/Address"}]},
    "Label": {"type": "string"},
}

# (argument schema, raw value the model writes, decoded value the client gets)
_SCHEMA_TYPE_CASES = [
    # A plain `$ref` to a definition.
    ({"$ref": "#/$defs/Address"}, '{"city": "Tokyo"}', {"city": "Tokyo"}),
    # A `$ref` wrapped in `allOf` so that it can carry a description, which is
    # how pydantic < 2.9 writes a nested model field with a description.
    (
        {"allOf": [{"$ref": "#/$defs/Address"}], "description": "Where to"},
        '{"city": "Tokyo"}',
        {"city": "Tokyo"},
    ),
    ({"allOf": [{"type": "boolean"}]}, "true", True),
    # A `$ref` as one branch of an `Optional[...]` union.
    ({"anyOf": [{"$ref": "#/$defs/Count"}, {"type": "null"}]}, "7", 7),
    # A branch without type information does not narrow the type.
    ({"allOf": [{"type": "integer"}, {"minimum": 1}]}, "7", 7),
    # A reference to a definition that is itself an `allOf`.
    ({"$ref": "#/$defs/Home"}, '{"city": "Tokyo"}', {"city": "Tokyo"}),
    # Resolved string types still keep the raw text.
    ({"$ref": "#/$defs/Label"}, "7", "7"),
    ({"allOf": [{"description": "Free text"}]}, "7", "7"),
]


def _schema_request(arg_schema: dict) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=MODEL,
        messages=[],
        tools=[
            ChatCompletionToolsParam(
                function=FunctionDefinition(
                    name="send",
                    parameters={
                        "type": "object",
                        "properties": {"arg": arg_schema},
                        "$defs": _SCHEMA_DEFS,
                    },
                ),
            ),
        ],
        tool_choice="auto",
    )


class TestHYV3SchemaTypes:
    @pytest.mark.parametrize(("arg_schema", "raw", "expected"), _SCHEMA_TYPE_CASES)
    def test_ref_and_all_of_resolve_value_type(
        self, hy_v3_tool_parser, arg_schema, raw, expected
    ):
        out = (
            f"<tool_calls><tool_call>send<tool_sep><arg_key>arg</arg_key>"
            f"<arg_value>{raw}</arg_value></tool_call></tool_calls>"
        )
        r = hy_v3_tool_parser.extract_tool_calls(
            out, request=_schema_request(arg_schema)
        )
        assert r.tools_called
        assert json.loads(r.tool_calls[0].function.arguments) == {"arg": expected}

    @pytest.mark.parametrize(("arg_schema", "raw", "expected"), _SCHEMA_TYPE_CASES)
    def test_ref_and_all_of_resolve_value_type_streaming(
        self, hy_v3_tool_parser, arg_schema, raw, expected
    ):
        # The value arrives in two deltas, so a schema wrongly read as a
        # string would stream the raw text as a partial string instead.
        half = len(raw) // 2
        deltas = [
            "<tool_calls>",
            "\n<tool_call>",
            "send",
            "<tool_sep>",
            "\n<arg_key>arg</arg_key>",
            "\n<arg_value>",
            raw[:half],
            raw[half:],
            "</arg_value>",
            "\n</tool_call>",
            "\n</tool_calls>",
        ]
        results = _simulate_streaming(
            hy_v3_tool_parser, deltas, _schema_request(arg_schema)
        )
        tc = _collect_streaming_tool_calls(results)
        assert len(tc) == 1 and tc[0]["name"] == "send"
        assert json.loads(tc[0]["arguments"]) == {"arg": expected}
