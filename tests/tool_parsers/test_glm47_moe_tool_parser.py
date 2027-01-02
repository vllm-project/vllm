# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Tests for the GLM-4.7 tool call parser."""

import dataclasses
import json
from unittest.mock import Mock

import pytest
from openai.types.responses import ResponseFunctionToolCall

from tests.parser.engine.replay_harness import collect_output
from vllm.entrypoints.generate.base.protocol import FunctionCall
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.openai.responses.utils import build_response_output_items
from vllm.exceptions import GenerationError
from vllm.parser.glm47_moe import Glm47MoeParser, glm47_moe_config
from vllm.tokenizers import get_tokenizer
from vllm.tool_parsers.glm47_moe_tool_parser import Glm47MoeModelToolParser

MODEL = "zai-org/GLM-4.7"


@pytest.fixture(scope="module")
def glm47_tokenizer():
    return get_tokenizer(tokenizer_name=MODEL)


@pytest.fixture
def sample_tools():
    return [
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


@pytest.fixture
def glm47_tool_parser(glm47_tokenizer, sample_tools):
    return Glm47MoeModelToolParser(glm47_tokenizer, tools=sample_tools)


@pytest.fixture
def mock_request(sample_tools) -> ChatCompletionRequest:
    request = Mock(spec=ChatCompletionRequest)
    request.tools = sample_tools
    request.tool_choice = "auto"
    return request


@pytest.fixture
def namespace_tool_request() -> ResponsesRequest:
    return ResponsesRequest.model_validate(
        {
            "input": "hi",
            "tools": [
                {
                    "type": "namespace",
                    "name": "mcp__computer_use",
                    "description": "Computer use tools.",
                    "tools": [
                        {
                            "type": "function",
                            "name": "get_app_state",
                            "description": "Get app state.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "app": {"type": "string"},
                                },
                            },
                        }
                    ],
                }
            ],
        }
    )


class TestGlm47ExtractToolCalls:
    def test_namespace_tool_call_round_trip_to_responses_output(
        self, glm47_tokenizer, namespace_tool_request
    ):
        parser = Glm47MoeModelToolParser(
            glm47_tokenizer, tools=namespace_tool_request.tools
        )
        out = (
            "<tool_call>mcp__computer_use__get_app_state"
            "<arg_key>app</arg_key>"
            "<arg_value>Google Chrome</arg_value>"
            "</tool_call>"
        )

        result = parser.extract_tool_calls(out, request=namespace_tool_request)

        assert result.tools_called
        tool_call = result.tool_calls[0].function
        assert tool_call == FunctionCall(
            name="mcp__computer_use__get_app_state",
            arguments='{"app": "Google Chrome"}',
        )

        output_items = build_response_output_items(
            reasoning=None,
            content=None,
            tool_calls=[tool_call],
            tools=namespace_tool_request.tools,
        )
        output_tool_call = output_items[0]
        assert isinstance(output_tool_call, ResponseFunctionToolCall)
        assert output_tool_call.name == "get_app_state"
        assert output_tool_call.namespace == "mcp__computer_use"

    def test_no_tool_call(self, glm47_tool_parser, mock_request):
        out = "This is a plain response."
        r = glm47_tool_parser.extract_tool_calls(out, request=mock_request)
        assert not r.tools_called
        assert r.content == out

    def test_zero_arg_inline(self, glm47_tool_parser, mock_request):
        out = "<tool_call>get_current_date</tool_call>"
        r = glm47_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.tools_called
        assert r.tool_calls[0].function.name == "get_current_date"
        assert json.loads(r.tool_calls[0].function.arguments) == {}
        assert r.content is None

    def test_zero_arg_newline(self, glm47_tool_parser, mock_request):
        out = "<tool_call>get_current_date\n</tool_call>"
        r = glm47_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.tools_called
        assert r.tool_calls[0].function.name == "get_current_date"

    def test_args_same_line(self, glm47_tool_parser, mock_request):
        out = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</arg_value></tool_call>"
        r = glm47_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.tools_called
        assert json.loads(r.tool_calls[0].function.arguments) == {"city": "Beijing"}

    def test_args_with_newlines(self, glm47_tool_parser, mock_request):
        out = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n</tool_call>"
        r = glm47_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.tools_called
        assert json.loads(r.tool_calls[0].function.arguments) == {"city": "Beijing"}

    def test_whitespace_preserved_in_arg_values(self, glm47_tool_parser, mock_request):
        out = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>  Beijing  </arg_value></tool_call>"
        r = glm47_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.tools_called
        assert json.loads(r.tool_calls[0].function.arguments) == {"city": "  Beijing  "}

    def test_content_before(self, glm47_tool_parser, mock_request):
        out = "Checking.<tool_call>get_current_date</tool_call>"
        r = glm47_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.tools_called
        assert r.content == "Checking."

    def test_multiple(self, glm47_tool_parser, mock_request):
        out = (
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</arg_value></tool_call>"
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Shanghai</arg_value></tool_call>"
        )
        r = glm47_tool_parser.extract_tool_calls(out, request=mock_request)
        assert len(r.tool_calls) == 2

    def test_empty_content_none(self, glm47_tool_parser, mock_request):
        out = "<tool_call>get_current_date</tool_call>"
        r = glm47_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.content is None

    def test_whitespace_content_none(self, glm47_tool_parser, mock_request):
        out = "  \n  <tool_call>get_current_date</tool_call>"
        r = glm47_tool_parser.extract_tool_calls(out, request=mock_request)
        assert r.content is None


def _reset(parser):
    parser.current_tool_name_sent = False
    parser.prev_tool_call_arr = []
    parser.current_tool_id = -1
    parser.streamed_args_for_tool = []
    parser._tool_call_ids = []
    parser._sent_content_idx = 0


class TestGlm47Streaming:
    def test_no_args(self, glm47_tool_parser, mock_request):
        _reset(glm47_tool_parser)
        chunks = ["<tool_call>", "get_current_date", "</tool_call>"]
        current_text = ""
        deltas = []
        for chunk in chunks:
            current_text += chunk
            delta = glm47_tool_parser.extract_tool_calls_streaming(
                previous_text="",
                current_text=current_text,
                delta_text=chunk,
                previous_token_ids=[],
                current_token_ids=[],
                delta_token_ids=[],
                request=mock_request,
            )
            if delta:
                deltas.append(delta)
        tool_calls = [
            tool_call for delta in deltas for tool_call in (delta.tool_calls or [])
        ]
        names = [
            tool_call.function.name
            for tool_call in tool_calls
            if tool_call.function and tool_call.function.name
        ]
        arguments = [
            tool_call.function.arguments
            for tool_call in tool_calls
            if tool_call.function and tool_call.function.arguments
        ]
        assert names == ["get_current_date"]
        assert "".join(arguments) == "{}"

    def test_with_args(self, glm47_tool_parser, mock_request):
        _reset(glm47_tool_parser)
        chunks = [
            "<tool_call>",
            "get_weather\n",
            "<arg_key>city</arg_key>",
            "<arg_value>",
            "Beijing",
            "</arg_value>",
            "</tool_call>",
        ]
        current_text = ""
        deltas = []
        for chunk in chunks:
            current_text += chunk
            delta = glm47_tool_parser.extract_tool_calls_streaming(
                previous_text="",
                current_text=current_text,
                delta_text=chunk,
                previous_token_ids=[],
                current_token_ids=[],
                delta_token_ids=[],
                request=mock_request,
            )
            if delta:
                deltas.append(delta)
        arguments = [
            tool_call.function.arguments
            for delta in deltas
            for tool_call in (delta.tool_calls or [])
            if tool_call.function and tool_call.function.arguments
        ]
        args = json.loads("".join(arguments))
        assert args["city"] == "Beijing"


JSON_TOOL = ChatCompletionToolsParam(
    function=FunctionDefinition(
        name="collect",
        parameters={
            "type": "object",
            "properties": {
                "context": {"type": "string"},
                "items": {"type": "array"},
                "options": {"type": ["object", "null"]},
                "loose": {"type": ["array", "string"]},
                "limit": {"type": "integer"},
            },
        },
    ),
)


def _xml_call(key: str, value: str, first: bool = False) -> tuple[str, str]:
    """Head and tail of a call whose open value `key` is `value`."""
    context = "<arg_key>context</arg_key><arg_value>daily</arg_value>\n"
    head = f"<tool_call>collect\n{'' if first else context}"
    head += f"<arg_key>{key}</arg_key><arg_value>{value}"
    tail = "</arg_value>\n<arg_key>limit</arg_key><arg_value>5</arg_value>\n"
    tail += f"{'' if not first else context}</tool_call>"
    return head, tail


def _stream_tool_args(parser, request, text: str, size: int) -> str:
    args = []
    for i in range(0, len(text), size):
        delta = parser.extract_tool_calls_streaming(
            previous_text=text[:i],
            current_text=text[: i + size],
            delta_text=text[i : i + size],
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=request,
        )
        for tool_call in (delta and delta.tool_calls) or []:
            if tool_call.function and tool_call.function.arguments:
                args.append(tool_call.function.arguments)
    return "".join(args)


def _json_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(messages=[], tools=[JSON_TOOL], tool_choice="auto")


class TestGlm47StreamingJsonArguments:
    """Object and array arguments stream while generated, as the JSON the
    non-streaming parse returns for them."""

    def test_split_surrogate_in_key_and_value(self, glm47_tokenizer):
        parser = Glm47MoeParser(glm47_tokenizer, [JSON_TOOL])
        request = _json_request()
        head, tail = _xml_call("options", "", first=True)
        face = "\U0001f600"
        expected = json.dumps(
            {"options": {face: face}, "limit": 5, "context": "daily"},
            ensure_ascii=False,
        )
        deltas = []
        for chunk in (head + r'{"\uD83D', "", r'\uDE00":"\uD83D', r"\uDE"):
            deltas.append(parser.parse_delta(chunk, [], request, finished=False))
            prefix = collect_output(deltas).tool_calls[0]["arguments"]
            assert expected.startswith(prefix)
        assert face in prefix
        deltas.append(parser.parse_delta('00"}' + tail, [], request, finished=True))
        assert collect_output(deltas).tool_calls[0]["arguments"] == expected

    @pytest.mark.parametrize("size", [1, None], ids=["character", "whole-response"])
    def test_consecutive_calls_keep_separate_container_values(
        self, glm47_tokenizer, size
    ):
        parser = Glm47MoeParser(glm47_tokenizer, [JSON_TOOL])
        request = _json_request()
        text = "".join(
            f"<tool_call>collect<arg_key>items</arg_key><arg_value>{rows}"
            f"</arg_value><arg_key>options</arg_key><arg_value>{options}"
            "</arg_value></tool_call>"
            for rows, options in [("[{}]", '{"nested":[]}'), ("[]", "null")]
        )
        size = size or len(text)
        deltas = [
            parser.parse_delta(
                text[i : i + size], [], request, finished=i + size >= len(text)
            )
            for i in range(0, len(text), size)
        ]
        calls = collect_output(deltas).tool_calls
        assert [call["name"] for call in calls] == ["collect", "collect"]
        assert [json.loads(call["arguments"]) for call in calls] == [
            {"items": [{}], "options": {"nested": []}},
            {"items": [], "options": None},
        ]

    def test_array_argument_streams_before_it_closes(self, glm47_tokenizer):
        request = _json_request()
        rows = [{"title": f"t{i}"} for i in range(20)]
        head, _ = _xml_call("items", json.dumps(rows))

        streamed = _stream_tool_args(
            Glm47MoeModelToolParser(glm47_tokenizer, tools=[JSON_TOOL]),
            request,
            head,
            size=7,
        )

        assert streamed.endswith('{"title": "t19"}]')

    @pytest.mark.parametrize("size", [1, 5])
    @pytest.mark.parametrize("first", [False, True], ids=["middle", "first"])
    @pytest.mark.parametrize(
        "key, value",
        [
            ("items", '[{"title": "a\\"b\\\\c\\/d", "text": "x <\\n> </arg_ y"}]'),
            ("items", "[\n  1, -0, 1.50, 1E5, -2e-3,\n  true, null, [], {}\n]"),
            ("items", '[[[{"a": [1, {"b": []}]}]], {"c": {}}]'),
            ("options", '{"e": "\\ud83d\\ude00\\u00e9", "raw": "é😀\\u2028\\u0000"}'),
            ("options", "  {}  "),
        ],
        ids=["escapes", "scalars", "nesting", "unicode", "whitespace"],
    )
    def test_streams_non_streaming_arguments(
        self, glm47_tokenizer, key, value, first, size
    ):
        request = _json_request()
        text = "".join(_xml_call(key, value, first))

        streamed = _stream_tool_args(
            Glm47MoeModelToolParser(glm47_tokenizer, tools=[JSON_TOOL]),
            request,
            text,
            size,
        )
        result = Glm47MoeModelToolParser(
            glm47_tokenizer, tools=[JSON_TOOL]
        ).extract_tool_calls(text, request)

        assert streamed == result.tool_calls[0].function.arguments
        assert json.loads(streamed)[key] == json.loads(value)

    def test_duplicate_keys_decode_as_non_streaming(self, glm47_tokenizer):
        request = _json_request()
        text = "".join(_xml_call("items", '[{"title": "a", "title": "b"}]'))

        streamed = _stream_tool_args(
            Glm47MoeModelToolParser(glm47_tokenizer, tools=[JSON_TOOL]),
            request,
            text,
            size=3,
        )
        result = Glm47MoeModelToolParser(
            glm47_tokenizer, tools=[JSON_TOOL]
        ).extract_tool_calls(text, request)

        assert json.loads(streamed) == json.loads(
            result.tool_calls[0].function.arguments
        )
        assert json.loads(streamed)["items"] == [{"title": "b"}]

    def test_duplicate_members_keep_wire_prefix_across_containers(
        self, glm47_tokenizer
    ):
        head, tail = _xml_call("items", '[{"x":1,"x":2}]')
        second = '</arg_value><arg_key>options</arg_key><arg_value>{"a":3,"a":4}'
        text = head + second + tail
        request = _json_request()
        parser = Glm47MoeModelToolParser(glm47_tokenizer, tools=[JSON_TOOL])

        streamed = _stream_tool_args(parser, request, text, size=1)
        assert '"items": [{"x": 1, "x": 2}]' in streamed
        assert '"options": {"a": 3, "a": 4}' in streamed
        result = parser.extract_tool_calls(text, request)
        assert json.loads(streamed) == json.loads(
            result.tool_calls[0].function.arguments
        )

    @pytest.mark.parametrize("size", [1, 128])
    @pytest.mark.parametrize(
        "value", ["[1] trailing", "[1, 2", "[NaN]", "[1e309]", r'["x\u12"]']
    )
    def test_invalid_container_aborts_stream(self, glm47_tokenizer, value, size):
        request = _json_request()
        text = "".join(_xml_call("items", value))
        parser = Glm47MoeParser(glm47_tokenizer, [JSON_TOOL])
        with pytest.raises(GenerationError, match="Invalid JSON"):
            _stream_tool_args(parser, request, text, size)
        result = parser.extract_tool_calls(text, request)
        assert json.loads(result.tool_calls[0].function.arguments)["items"] == value

    def test_truncated_streamed_container(self, glm47_tokenizer):
        request = _json_request()
        head, _ = _xml_call("items", "[1")
        parser = Glm47MoeParser(glm47_tokenizer, [JSON_TOOL])
        assert _stream_tool_args(parser, request, head, size=3).endswith("[")
        with pytest.raises(GenerationError, match="Incomplete"):
            parser.finish_streaming()

    @pytest.mark.parametrize(
        "first, between, second",
        [
            ("[1]", "", "[2]"),
            ("[1]", "", "[true]"),
            ("[1]", "", "[1]"),
            pytest.param(
                f"[{2**53}]",
                "<arg_key>options</arg_key><arg_value>{}</arg_value>",
                f"[{2**53 + 1}]",
                id="large-integers",
            ),
        ],
    )
    def test_repeated_container_argument(self, glm47_tokenizer, first, between, second):
        request = _json_request()
        head, tail = _xml_call("items", first)
        repeat = f"<arg_key>items</arg_key><arg_value>{second}"
        text = head + "</arg_value>" + between + repeat + tail
        parser = Glm47MoeParser(glm47_tokenizer, [JSON_TOOL])
        if first == second:
            streamed = _stream_tool_args(parser, request, text, size=3)
            assert json.loads(streamed)["items"] == json.loads(first)
        else:
            with pytest.raises(GenerationError, match="changed"):
                _stream_tool_args(parser, request, text, size=3)
        result = parser.extract_tool_calls(text, request)
        final = json.loads(result.tool_calls[0].function.arguments)
        assert json.dumps(final["items"]) == second

    def test_value_that_may_stay_a_string_waits_for_close(self, glm47_tokenizer):
        """`["array", "string"]` keeps a value that is not JSON as a string,
        which streaming it as JSON could not become."""
        request = _json_request()
        head, tail = _xml_call("loose", '[{"title": "a"}]')
        parser = Glm47MoeModelToolParser(glm47_tokenizer, tools=[JSON_TOOL])

        streamed_head = _stream_tool_args(parser, request, head, size=3)
        streamed_tail = _stream_tool_args(parser, request, tail, size=3)
        result = Glm47MoeModelToolParser(
            glm47_tokenizer, tools=[JSON_TOOL]
        ).extract_tool_calls(head + tail, request)

        assert streamed_head == '{"context": "daily", "loose": '
        assert streamed_head + streamed_tail == result.tool_calls[0].function.arguments

    def test_conversions_do_not_grow_with_argument_length(self, glm47_tokenizer):
        """The open value streams without re-running the converter."""
        request = _json_request()

        def streaming_conversions(rows: int) -> int:
            calls = 0
            base = glm47_moe_config()
            base_converter = base.arg_converter
            assert base_converter is not None

            def counting_converter(raw_args: str, partial: bool) -> str:
                nonlocal calls
                calls += partial
                return base_converter(raw_args, partial)

            parser = Glm47MoeParser(
                glm47_tokenizer,
                [JSON_TOOL],
                parser_engine_config=dataclasses.replace(
                    base, arg_converter=counting_converter
                ),
            )
            value = json.dumps([{"title": "a > b"}] * rows)
            _stream_tool_args(parser, request, "".join(_xml_call("items", value)), 4)
            return calls

        assert streaming_conversions(rows=10) == streaming_conversions(rows=100)

    def test_many_strings_in_one_chunk_copy_linear_text(self):
        from vllm.parser.engine.json_arg_stream import JsonContainerStreamer

        sliced_chars = 0

        class CountingText(str):
            def __getitem__(self, index):
                nonlocal sliced_chars
                result = super().__getitem__(index)
                if isinstance(index, slice):
                    sliced_chars += len(result)
                return result

        text = json.dumps([{"a": "b"}] * 128)
        streamer = JsonContainerStreamer()
        assert streamer.feed(CountingText(text)) == text
        streamer.close()
        assert sliced_chars <= 2 * len(text)
