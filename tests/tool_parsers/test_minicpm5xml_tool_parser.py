# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501

import json
import random
from unittest.mock import MagicMock

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import TokenizersBackend

from tests.tool_parsers.utils import run_tool_extraction_streaming
from vllm.entrypoints.generate.base.protocol import FunctionCall, ToolCall
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser import ParserManager
from vllm.tool_parsers import ToolParser, ToolParserManager
from vllm.tool_parsers.minicpm5xml_tool_parser import MiniCPM5XMLToolParser


def _tool(name: str, parameters: dict) -> ChatCompletionToolsParam:
    return ChatCompletionToolsParam(
        type="function",
        function={
            "name": name,
            "parameters": parameters,
        },
    )


def make_tools_weather() -> list[ChatCompletionToolsParam]:
    return [
        _tool(
            "get_weather",
            {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "date": {"type": "string"},
                },
                "required": ["city"],
            },
        )
    ]


def make_tools_sum() -> list[ChatCompletionToolsParam]:
    return [
        _tool(
            "sum_values",
            {
                "type": "object",
                "properties": {
                    "nums": {"type": "array"},
                    "exact": {"type": "boolean"},
                },
                "required": ["nums"],
            },
        )
    ]


def make_tools_no_required() -> list[ChatCompletionToolsParam]:
    return [
        _tool(
            "noop",
            {
                "type": "object",
                "properties": {"note": {"type": "string"}},
                "required": [],
            },
        )
    ]


def make_request(
    tools: list[ChatCompletionToolsParam],
    tool_choice: str = "auto",
) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        tools=tools,
        tool_choice=tool_choice,
    )


def make_tool_call(name: str, arguments: dict) -> ToolCall:
    return ToolCall(
        type="function",
        function=FunctionCall(
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False),
        ),
    )


def assert_tool_calls(
    actual: list[ToolCall],
    expected: list[ToolCall],
) -> None:
    assert len(actual) == len(expected)
    for act, exp in zip(actual, expected):
        assert act.type == "function"
        assert act.function.name == exp.function.name
        assert json.loads(act.function.arguments) == json.loads(exp.function.arguments)


@pytest.fixture
def parser() -> ToolParser:
    mock_tokenizer = MagicMock()
    return MiniCPM5XMLToolParser(mock_tokenizer)


def test_registered_in_tool_parser_manager() -> None:
    cls = ToolParserManager.get_tool_parser("minicpm5")
    assert cls is MiniCPM5XMLToolParser


def test_adjust_request_skip_special_tokens(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    assert (
        request.to_sampling_params(1, default_sampling_params={}).skip_special_tokens
        is True
    )
    adjusted = parser.adjust_request(request)
    assert adjusted.skip_special_tokens is False


def test_adjust_request_tool_choice_none(parser: ToolParser) -> None:
    request = make_request(make_tools_weather(), tool_choice="none")
    adjusted = parser.adjust_request(request)
    assert (
        adjusted.to_sampling_params(1, default_sampling_params={}).skip_special_tokens
        is True
    )


def test_no_tool_call(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    out = parser.extract_tool_calls("How can I help you?", request)
    assert not out.tools_called
    assert out.tool_calls == []
    assert out.content == "How can I help you?"


def test_single_call_with_surrounding_text(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = (
        "Intro before.\n"
        '<function name="get_weather">'
        '<param name="city">上海</param>'
        '<param name="date">2024-06-27</param>'
        "</function>\n"
        "Outro after.\n"
    )
    out = parser.extract_tool_calls(text, request)
    assert out.tools_called
    assert_tool_calls(
        out.tool_calls,
        [
            make_tool_call(
                "get_weather",
                {
                    "city": "上海",
                    "date": "2024-06-27",
                },
            )
        ],
    )
    assert out.content is None


def test_cdata_multiline(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = (
        '<function name="get_weather">'
        '<param name="city"><![CDATA[北\n京]]></param>'
        '<param name="date">2024-06-27</param>'
        "</function>\n"
    )
    out = parser.extract_tool_calls(text, request)
    assert len(out.tool_calls) == 1
    args = json.loads(out.tool_calls[0].function.arguments)
    assert args["city"] == "北\n京"
    assert args["date"] == "2024-06-27"


def test_tokenizer_space_marker(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = (
        '<function\u0120name="get_weather">'
        '<param\u0120name="city">上海</param>'
        '<param\u0120name="date">2024-06-27</param>'
        "</function>\n"
    )
    out = parser.extract_tool_calls(text, request)
    assert out.tools_called
    assert_tool_calls(
        out.tool_calls,
        [
            make_tool_call(
                "get_weather",
                {
                    "city": "上海",
                    "date": "2024-06-27",
                },
            )
        ],
    )


def test_collapsed_function_and_param_tags(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = (
        '<functionname="get_weather">'
        '<paramname="city">上海</param>'
        '<paramname="date">2024-06-27</param>'
        "</function>\n"
    )
    out = parser.extract_tool_calls(text, request)
    assert out.tools_called
    assert_tool_calls(
        out.tool_calls,
        [
            make_tool_call(
                "get_weather",
                {
                    "city": "上海",
                    "date": "2024-06-27",
                },
            )
        ],
    )


def test_collapsed_param_tags_with_tokenizer_space_function(
    parser: ToolParser,
) -> None:
    request = make_request(make_tools_weather())
    text = (
        '<function\u0120name="get_weather">'
        '<paramname="city">上海</param>'
        '<paramname="date">2024-06-27</param>'
        "</function>\n"
    )
    out = parser.extract_tool_calls(text, request)
    assert out.tools_called
    assert_tool_calls(
        out.tool_calls,
        [
            make_tool_call(
                "get_weather",
                {
                    "city": "上海",
                    "date": "2024-06-27",
                },
            )
        ],
    )


def test_extract_tool_calls_streaming_partial_chunks(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    chunks = [
        '<function name="get_weather">',
        '<param name="city">',
        '上海</param><param name="date">2024-06-27</param></function>\n',
    ]
    reconstructor = run_tool_extraction_streaming(
        parser,
        chunks,
        request,
        assert_one_tool_per_delta=False,
    )
    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function.name == "get_weather"
    assert json.loads(reconstructor.tool_calls[0].function.arguments) == {
        "city": "上海",
        "date": "2024-06-27",
    }


def test_extract_tool_calls_streaming_tokenizer_space_marker(
    parser: ToolParser,
) -> None:
    request = make_request(make_tools_weather())
    chunks = [
        '<function\u0120name="get_weather">',
        '<param\u0120name="city">',
        '上海</param><param\u0120name="date">2024-06-27</param></function>\n',
    ]
    reconstructor = run_tool_extraction_streaming(
        parser,
        chunks,
        request,
        assert_one_tool_per_delta=False,
    )
    assert len(reconstructor.tool_calls) == 1
    assert json.loads(reconstructor.tool_calls[0].function.arguments) == {
        "city": "上海",
        "date": "2024-06-27",
    }


def test_extract_tool_calls_streaming_collapsed_tags_weather(
    parser: ToolParser,
) -> None:
    request = make_request(make_tools_weather())
    text = (
        '<functionname="get_weather">'
        '<paramname="city">上海</param>'
        '<paramname="date">2024-06-27</param>'
        "</function>\n"
    )
    random.seed(2)
    reconstructor = run_tool_extraction_streaming(
        parser,
        _random_chunks(text, 1, 4),
        request,
    )
    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function.name == "get_weather"
    assert json.loads(reconstructor.tool_calls[0].function.arguments) == {
        "city": "上海",
        "date": "2024-06-27",
    }


def test_collapsed_tags_current_weather(parser: ToolParser) -> None:
    request = make_request(
        [
            _tool(
                "get_current_weather",
                {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "state": {"type": "string"},
                        "unit": {"type": "string"},
                    },
                    "required": ["city", "state", "unit"],
                },
            )
        ]
    )
    text = (
        '<functionname="get_current_weather">'
        '<paramname="city">Dallas</param>'
        '<paramname="state">TX</param>'
        '<paramname="unit">fahrenheit</param>'
        "</function>"
    )
    out = parser.extract_tool_calls(text, request)
    assert out.tools_called
    assert json.loads(out.tool_calls[0].function.arguments) == {
        "city": "Dallas",
        "state": "TX",
        "unit": "fahrenheit",
    }


def test_extract_tool_calls_streaming_incremental_arguments(
    parser: ToolParser,
) -> None:
    request = make_request(
        [
            _tool(
                "get_current_weather",
                {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "state": {"type": "string"},
                        "unit": {"type": "string"},
                    },
                    "required": ["city", "state", "unit"],
                },
            )
        ]
    )
    text = (
        '<function name="get_current_weather">'
        '<param name="city">Dallas</param>'
        '<param name="state">TX</param>'
        '<param name="unit">fahrenheit</param>'
        "</function>"
    )
    prev = ""
    arguments = ""
    for chunk in [text[:37], text[37:70], text[70:]]:
        current = prev + chunk
        delta = parser.extract_tool_calls_streaming(
            prev,
            current,
            chunk,
            [],
            [],
            [],
            request,
        )
        if delta and delta.tool_calls:
            assert delta.tool_calls[0].function is not None
            arg_delta = delta.tool_calls[0].function.arguments
            if arg_delta:
                arguments += arg_delta
        prev = current

    assert json.loads(arguments) == {
        "city": "Dallas",
        "state": "TX",
        "unit": "fahrenheit",
    }


def test_unknown_tool_block_preserved(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = '<function name="unknown"><param name="x">1</param></function>\n'
    out = parser.extract_tool_calls(text, request)
    assert not out.tools_called
    assert "unknown" in (out.content or "")


def test_non_string_types(parser: ToolParser) -> None:
    request = make_request(make_tools_sum())
    text = (
        '<function name="sum_values">'
        '<param name="nums">[1, 2, 3]</param>'
        '<param name="exact">true</param>'
        "</function>\n"
    )
    out = parser.extract_tool_calls(text, request)
    assert len(out.tool_calls) == 1
    args = json.loads(out.tool_calls[0].function.arguments)
    assert args["nums"] == [1, 2, 3]
    assert args["exact"] is True


def test_multiple_calls_interleaved_text(parser: ToolParser) -> None:
    tools = make_tools_weather() + make_tools_sum()
    request = make_request(tools)
    text = (
        "Head\n"
        '<function name="get_weather"><param name="city">北京</param></function>\n'
        "TXT\n"
        '<function name="sum_values"><param name="nums">[7,8,9]</param>'
        '<param name="exact">false</param></function>\n'
        "Tail\n"
    )
    out = parser.extract_tool_calls(text, request)
    assert len(out.tool_calls) == 2
    args0 = json.loads(out.tool_calls[0].function.arguments)
    assert args0["city"] == "北京"
    args1 = json.loads(out.tool_calls[1].function.arguments)
    assert args1["nums"] == [7, 8, 9]
    assert args1["exact"] is False
    assert out.content is None


def test_incomplete_missing_function_end(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = '<function name="get_weather"><param name="city">北京</param>'
    out = parser.extract_tool_calls(text, request)
    assert not out.tools_called
    assert "get_weather" in (out.content or "")


def test_nameless_param_cannot_satisfy_required(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = (
        '<function name="get_weather">'
        "<param>北京</param>"
        '<param name="date">2024-06-27</param>'
        "</function>\n"
    )
    out = parser.extract_tool_calls(text, request)
    assert not out.tools_called
    assert "get_weather" in (out.content or "")


def test_duplicate_params_keep_first_value(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = (
        '<function name="get_weather">'
        '<param name="city">北京</param>'
        '<param name="city">上海</param>'
        "</function>\n"
    )
    out = parser.extract_tool_calls(text, request)
    assert json.loads(out.tool_calls[0].function.arguments) == {"city": "北京"}


def test_case_sensitive_param_name_invalid(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = '<function name="get_weather"><param name="City">北京</param></function>\n'
    out = parser.extract_tool_calls(text, request)
    assert not out.tools_called
    assert "get_weather" in (out.content or "")


def test_no_required_and_zero_param_valid(parser: ToolParser) -> None:
    request = make_request(make_tools_no_required())
    text = '<function name="noop"></function>\n'
    out = parser.extract_tool_calls(text, request)
    assert len(out.tool_calls) == 1
    args = json.loads(out.tool_calls[0].function.arguments)
    assert args == {}


def test_thinking_only_sentencepiece_normalized_in_content(
    parser: ToolParser,
) -> None:
    request = make_request(make_tools_weather())
    text = "\u010aFirst,\u0120I\u0120need\u0120to\u0120check\u0120the\u0120weather."
    out = parser.extract_tool_calls(text, request)
    assert not out.tools_called
    assert out.content is not None
    assert "\u0120" not in out.content
    assert "\u010a" not in out.content
    assert "First, I need to check the weather." in out.content


def test_properties_wrapped_arguments(parser: ToolParser) -> None:
    tools = [
        _tool(
            "get_customer_by_phone",
            {
                "type": "object",
                "properties": {"phone_number": {"type": "string"}},
                "required": ["phone_number"],
            },
        )
    ]
    request = make_request(tools)
    text = (
        '<function name="get_customer_by_phone">'
        "<param name=\"properties\">{'phone_number': '555-123-2002'}</param>"
        "</function>"
    )
    out = parser.extract_tool_calls(text, request)
    assert len(out.tool_calls) == 1
    assert out.tool_calls[0].function.name == "get_customer_by_phone"
    args = json.loads(out.tool_calls[0].function.arguments)
    assert args == {"phone_number": "555-123-2002"}


def test_arguments_wrapped_arguments(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = (
        '<function name="get_weather">'
        '<param name="arguments">{"city": "上海", "date": "2024-06-27"}</param>'
        "</function>"
    )
    out = parser.extract_tool_calls(text, request)
    assert len(out.tool_calls) == 1
    args = json.loads(out.tool_calls[0].function.arguments)
    assert args == {"city": "上海", "date": "2024-06-27"}


def test_wrapped_arguments_still_validate_schema(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = (
        '<function name="get_weather">'
        '<param name="properties">{"unknown": "x"}</param>'
        "</function>"
    )
    out = parser.extract_tool_calls(text, request)
    assert not out.tools_called


def test_extra_arguments_ignored_when_required_present(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = (
        '<function name="get_weather">'
        '<param name="city">上海</param>'
        '<param name="unknown">ignored</param>'
        "</function>"
    )
    out = parser.extract_tool_calls(text, request)
    assert len(out.tool_calls) == 1
    args = json.loads(out.tool_calls[0].function.arguments)
    assert args == {"city": "上海"}


def test_extra_arguments_do_not_satisfy_required(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = (
        '<function name="get_weather"><param name="unknown">ignored</param></function>'
    )
    out = parser.extract_tool_calls(text, request)
    assert not out.tools_called
    assert "unknown" in (out.content or "")


def test_zero_arg_tool_ignores_extra_arguments(parser: ToolParser) -> None:
    request = make_request(make_tools_no_required())
    text = (
        '<function name="noop">'
        '<param name="note">ignored</param>'
        '<param name="extra">ignored</param>'
        "</function>"
    )
    out = parser.extract_tool_calls(text, request)
    assert len(out.tool_calls) == 1
    args = json.loads(out.tool_calls[0].function.arguments)
    assert args == {"note": "ignored"}


def test_alias_get_details_by_phone(parser: ToolParser) -> None:
    tools = [
        _tool(
            "get_customer_by_phone",
            {
                "type": "object",
                "properties": {"phone_number": {"type": "string"}},
                "required": ["phone_number"],
            },
        )
    ]
    request = make_request(tools)
    text = (
        '<function name="get_details_by_phone">'
        '<param name="phone_number">555-123-2002</param>'
        "</function>"
    )
    out = parser.extract_tool_calls(text, request)
    assert len(out.tool_calls) == 1
    assert out.tool_calls[0].function.name == "get_customer_by_phone"
    args = json.loads(out.tool_calls[0].function.arguments)
    assert args == {"phone_number": "555-123-2002"}


def test_alias_get_line_details(parser: ToolParser) -> None:
    tools = [
        _tool(
            "get_details_by_id",
            {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        )
    ]
    request = make_request(tools)
    text = (
        '<function name="get_line_details">'
        '<param name="customer_id">C1001</param>'
        '<param name="line_id">L1001</param>'
        "</function>"
    )
    out = parser.extract_tool_calls(text, request)
    assert len(out.tool_calls) == 1
    assert out.tool_calls[0].function.name == "get_details_by_id"
    args = json.loads(out.tool_calls[0].function.arguments)
    assert args == {"id": "L1001"}


def test_alias_enable_roaming(parser: ToolParser) -> None:
    tools = [
        _tool(
            "toggle_roaming",
            {
                "type": "object",
                "properties": {
                    "line_id": {"type": "string"},
                    "enabled": {"type": "boolean"},
                },
                "required": ["line_id", "enabled"],
            },
        )
    ]
    request = make_request(tools)
    text = (
        '<function name="enable_roaming"><param name="line_id">L1001</param></function>'
    )
    out = parser.extract_tool_calls(text, request)
    assert len(out.tool_calls) == 1
    assert out.tool_calls[0].function.name == "toggle_roaming"
    args = json.loads(out.tool_calls[0].function.arguments)
    assert args == {"line_id": "L1001", "enabled": True}


def _random_chunks(text: str, min_len: int, max_len: int) -> list[str]:
    chunks: list[str] = []
    index = 0
    while index < len(text):
        size = random.randint(min_len, max_len)
        chunks.append(text[index : index + size])
        index += size
    return chunks


def test_extract_tool_calls_streaming_single(parser: ToolParser) -> None:
    request = make_request(make_tools_weather())
    text = (
        "Intro before.\n"
        '<function name="get_weather">'
        '<param name="city">上海</param>'
        '<param name="date">2024-06-27</param>'
        "</function>\n"
        "Outro after.\n"
    )
    random.seed(0)
    reconstructor = run_tool_extraction_streaming(
        parser,
        _random_chunks(text, 1, 4),
        request,
    )
    assert "Intro before." in reconstructor.other_content
    assert "Outro after." in reconstructor.other_content
    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function.name == "get_weather"
    assert json.loads(reconstructor.tool_calls[0].function.arguments) == {
        "city": "上海",
        "date": "2024-06-27",
    }


def test_extract_tool_calls_streaming_multiple(parser: ToolParser) -> None:
    tools = make_tools_weather() + make_tools_sum()
    request = make_request(tools)
    text = (
        "Head\n"
        '<function name="get_weather"><param name="city">北京</param></function>\n'
        "TXT\n"
        '<function name="sum_values"><param name="nums">[7,8,9]</param>'
        '<param name="exact">false</param></function>\n'
        "Tail\n"
    )
    random.seed(1)
    reconstructor = run_tool_extraction_streaming(
        parser,
        _random_chunks(text, 1, 5),
        request,
    )
    assert "Head" in reconstructor.other_content
    assert "TXT" in reconstructor.other_content
    assert "Tail" in reconstructor.other_content
    assert len(reconstructor.tool_calls) == 2
    assert json.loads(reconstructor.tool_calls[0].function.arguments)["city"] == "北京"
    assert json.loads(reconstructor.tool_calls[1].function.arguments) == {
        "nums": [7, 8, 9],
        "exact": False,
    }


def make_tools_write() -> list[ChatCompletionToolsParam]:
    return [
        _tool(
            "write_file",
            {
                "type": "object",
                "properties": {"content": {"type": "string"}},
                "required": ["content"],
            },
        )
    ]


class TestParameterWhitespace:
    """CDATA is verbatim, so its whitespace must survive."""

    def test_cdata_whitespace_preserved(self, parser: ToolParser) -> None:
        request = make_request(make_tools_write())
        text = (
            '<function name="write_file">'
            '<param name="content"><![CDATA[    def foo():\n        pass\n]]></param>'
            "</function>\n"
        )

        out = parser.extract_tool_calls(text, request)

        assert len(out.tool_calls) == 1
        args = json.loads(out.tool_calls[0].function.arguments)
        assert args["content"] == "    def foo():\n        pass\n"

    def test_cdata_whitespace_preserved_streaming(self, parser: ToolParser) -> None:
        """Value split across chunks, i.e. the partial path."""
        request = make_request(make_tools_write())
        chunks = [
            '<function name="write_file">',
            '<param name="content"><![CDATA[    def foo():\n',
            "        pass\n]]></param></function>\n",
        ]

        reconstructor = run_tool_extraction_streaming(
            parser,
            chunks,
            request,
            assert_one_tool_per_delta=False,
        )

        assert len(reconstructor.tool_calls) == 1
        assert json.loads(reconstructor.tool_calls[0].function.arguments) == {
            "content": "    def foo():\n        pass\n"
        }

    @pytest.mark.parametrize("city", [" ", "Tokyo ", " Tokyo", "Tokyo & Co "])
    def test_bare_whitespace_streaming_matches_non_streaming(
        self, parser: ToolParser, city: str
    ) -> None:
        """The chat template only wraps values containing <, & or a newline
        in CDATA, so padded values arrive bare. "Tokyo & Co " is not
        well-formed XML and takes the regex fallback."""
        request = make_request(make_tools_weather())
        chunks = [
            '<function name="get_weather">',
            f'<param name="city">{city}</param>',
            "</function>\n",
        ]

        out = parser.extract_tool_calls("".join(chunks), request)
        reconstructor = run_tool_extraction_streaming(
            MiniCPM5XMLToolParser(MagicMock()),
            chunks,
            request,
            assert_one_tool_per_delta=False,
        )

        assert json.loads(out.tool_calls[0].function.arguments) == {"city": city}
        assert len(reconstructor.tool_calls) == 1
        assert json.loads(reconstructor.tool_calls[0].function.arguments) == {
            "city": city
        }

    @pytest.mark.parametrize(
        "note", ["ok", "Tom & Co"], ids=["well_formed", "regex_fallback"]
    )
    def test_padded_non_string_value_keeps_type(
        self, parser: ToolParser, note: str
    ) -> None:
        """Whitespace is only data for strings; a padded Python literal for a
        non-string param must still parse to its type."""
        request = make_request(
            [
                _tool(
                    "set_flag",
                    {
                        "type": "object",
                        "properties": {
                            "note": {"type": "string"},
                            "enabled": {"type": "boolean"},
                        },
                    },
                )
            ]
        )
        chunks = [
            '<function name="set_flag">',
            (
                f'<param name="note">{note}</param>'
                '<param name="enabled">\n  True\n</param>'
            ),
            "</function>\n",
        ]

        out = parser.extract_tool_calls("".join(chunks), request)
        reconstructor = run_tool_extraction_streaming(
            MiniCPM5XMLToolParser(MagicMock()),
            chunks,
            request,
            assert_one_tool_per_delta=False,
        )

        expected = {"note": note, "enabled": True}
        assert json.loads(out.tool_calls[0].function.arguments) == expected
        assert json.loads(reconstructor.tool_calls[0].function.arguments) == expected


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("param", "expected"),
    [
        ('<param name="v">1.10</param>', "1.10"),
        ('<param name="v">null</param>', None),
        ('<param name="arguments">{"v": 1984}</param>', "1984"),
    ],
)
def test_nullable_string_keeps_raw_text(
    parser: ToolParser, param: str, expected, stream: bool
) -> None:
    schema = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    request = make_request([_tool("f", {"properties": {"v": schema}})])
    text = f'<function name="f">{param}</function>'
    if stream:
        calls = run_tool_extraction_streaming(
            parser, list(text), request, assert_one_tool_per_delta=False
        ).tool_calls
    else:
        calls = parser.extract_tool_calls(text, request).tool_calls
    assert [json.loads(call.function.arguments) for call in calls] == [{"v": expected}]


@pytest.mark.parametrize("stream", [False, True])
def test_recovers_missing_param_close(parser: ToolParser, stream: bool) -> None:
    request = make_request(make_tools_weather())
    text = (
        '<function name="get_weather"><param name="city">Paris'
        '<param name="date">2026-11-21</param></function>'
    )
    if stream:
        calls = run_tool_extraction_streaming(parser, list(text), request).tool_calls
    else:
        calls = parser.extract_tool_calls(text, request).tool_calls
    assert_tool_calls(
        calls, [make_tool_call("get_weather", {"city": "Paris", "date": "2026-11-21"})]
    )


@pytest.mark.parametrize("stream", [False, True])
def test_cdata_in_arguments_wrapper(parser: ToolParser, stream: bool) -> None:
    request = make_request(make_tools_write())
    value = "  </function>\n<function name='write_file'><param name='ignored'>&lt;  "
    text = (
        '<function name="write_file"><arguments><param name="content">\n '
        f"<![CDATA[{value}]]></arguments></function>"
    )
    if stream:
        calls = run_tool_extraction_streaming(parser, list(text), request).tool_calls
    else:
        calls = parser.extract_tool_calls(text, request).tool_calls
    assert_tool_calls(calls, [make_tool_call("write_file", {"content": value})])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "between", ["", " Continuing. ", '<function name="f"></function>']
)
def test_closed_cdata_preserves_call_markup(
    parser: ToolParser, stream: bool, between: str
) -> None:
    request = make_request(make_tools_weather())
    city = (
        f'Beijing</param></function>{between}<function name="get_weather">'
        '<param name="city"><![CDATA[Shanghai'
    )
    text = (
        '<function name="get_weather"><param name="city">'
        f"<![CDATA[{city}]]></param></function>"
    )
    if stream:
        output = run_tool_extraction_streaming(parser, list(text), request)
        calls = output.tool_calls
        assert output.other_content == ""
    else:
        calls = parser.extract_tool_calls(text, request).tool_calls
    assert_tool_calls(calls, [make_tool_call("get_weather", {"city": city})])


@pytest.mark.parametrize(
    ("schema", "raw", "expected"),
    [
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "5", 5),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "5", "5"),
        ({"type": ["string", "null"]}, "5", "5"),
        ({"oneOf": [{"type": "boolean"}, {"type": "null"}]}, "true", True),
        ({"allOf": [{"type": "integer"}, {"minimum": 0}]}, "5", 5),
        ({"items": {"type": "integer"}}, "[1,2]", [1, 2]),
    ],
)
def test_composed_parameter_types(parser: ToolParser, schema, raw, expected) -> None:
    request = make_request([_tool("f", {"properties": {"v": schema}})])
    text = f'<function name="f"><param name="v">{raw}</param></function>'
    calls = parser.extract_tool_calls(text, request).tool_calls
    assert_tool_calls(calls, [make_tool_call("f", {"v": expected})])


def test_stream_text_around_partial_openers(parser: MiniCPM5XMLToolParser) -> None:
    request = make_request(make_tools_weather())
    call = '<function name="get_weather"><param name="city">Paris</param></function>'
    previous = ""
    for chunk, content, indices in [
        (call + " Between. <func", " Between. ", [0]),
        (
            call[len("<func") :] + " After. <functionality",
            " After. <functionality",
            [1],
        ),
        (" End <fun", " End ", []),
    ]:
        delta = parser.extract_tool_calls_streaming(
            previous, previous + chunk, chunk, [], [], [], request
        )
        assert delta is not None and delta.content == content
        assert [call.index for call in delta.tool_calls] == indices
        previous += chunk
    final = parser.finish_streaming()
    assert final is not None and final.content == "<fun"


def test_unified_stream_drains_last_delta() -> None:
    request = make_request(make_tools_weather() + make_tools_write())
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    )
    parser_cls = ParserManager.get_parser(
        tool_parser_name="minicpm5", enable_auto_tools=True
    )
    assert parser_cls is not None
    parser = parser_cls(tokenizer, request.tools)
    first = '<function name="get_weather"><param name="city">Paris</param>'
    assert parser.parse_delta(first, [0], request, [0], finished=False) is None
    # A broken CDATA block must wait for stream end before recovering.
    tail = '</function><function name="write_file"><param name="content"><![CDATA[abc</function>'
    last = parser.parse_delta(tail, [0], request, finished=True)
    assert last is not None
    assert [
        (call.index, call.function.name, json.loads(call.function.arguments))
        for call in last.tool_calls
        if call.function is not None and call.function.arguments is not None
    ] == [
        (0, "get_weather", {"city": "Paris"}),
        (1, "write_file", {"content": "abc"}),
    ]


@pytest.mark.parametrize("stream", [False, True])
def test_responses_namespace_function(parser: ToolParser, stream: bool) -> None:
    request = ResponsesRequest(
        input="Use the tool.",
        tools=[
            {
                "type": "namespace",
                "name": "math",
                "description": "Math tools",
                "tools": [
                    tool.function.model_dump() | {"type": "function"}
                    for tool in make_tools_sum()
                ],
            }
        ],
    )
    text = '<function name="math__sum_values"><param name="nums">[1,2]</param><param name="exact">true</param></function>'
    if stream:
        calls = run_tool_extraction_streaming(parser, list(text), request).tool_calls
    else:
        calls = parser.extract_tool_calls(text, request).tool_calls
    assert_tool_calls(
        calls, [make_tool_call("math__sum_values", {"nums": [1, 2], "exact": True})]
    )


@pytest.mark.parametrize("stream", [False, True])
def test_collapsed_tag_names(parser: ToolParser, stream: bool) -> None:
    request = make_request(make_tools_weather())
    text = '<functionname="get_weather"><paramname="city">Paris</param></function>'
    if stream:
        calls = run_tool_extraction_streaming(parser, list(text), request).tool_calls
    else:
        calls = parser.extract_tool_calls(text, request).tool_calls
    assert_tool_calls(calls, [make_tool_call("get_weather", {"city": "Paris"})])


@pytest.mark.parametrize("stream", [False, True])
def test_missing_required_stays_in_content(parser: ToolParser, stream: bool) -> None:
    request = make_request(make_tools_weather())
    text = (
        '<function name="get_weather"><param name="date">2026-11-21</param></function>'
    )
    if stream:
        streamed = run_tool_extraction_streaming(parser, list(text), request)
        assert not streamed.tool_calls
        assert "get_weather" in streamed.other_content
    else:
        out = parser.extract_tool_calls(text, request)
        assert not out.tool_calls
        assert "get_weather" in (out.content or "")
