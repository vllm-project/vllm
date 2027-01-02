# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from unittest.mock import MagicMock

import pytest

from tests.tool_parsers.common_tests import (
    ToolParserTestConfig,
    ToolParserTests,
)
from tests.tool_parsers.utils import run_tool_extraction_streaming
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers import ToolParserManager


class TestPhi4MiniToolParser(ToolParserTests):
    @pytest.fixture
    def tokenizer(
        self, default_tokenizer: TokenizerLike, monkeypatch: pytest.MonkeyPatch
    ) -> TokenizerLike:
        """Add some phi4mini specific tokens to the default vocab."""
        tokenizer = default_tokenizer
        tokenizer_vocab = tokenizer.get_vocab()
        tokenizer_vocab.update(
            {
                "functools": 32000,
            }
        )
        monkeypatch.setattr(
            tokenizer, "get_vocab", MagicMock(return_value=tokenizer_vocab)
        )
        return tokenizer

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        return ToolParserTestConfig(
            parser_name="phi4_mini_json",
            # Test data
            no_tool_calls_output="This is a regular response without any tool calls.",
            single_tool_call_output=(
                'functools[{"name": "get_weather", "arguments": {"city": "Tokyo"}}]'
            ),
            parallel_tool_calls_output="""functools[
  {"name": "get_weather", "arguments": {"city": "Tokyo"}},
  {"name": "get_time", "arguments": {"timezone": "Asia/Tokyo"}}
]""",
            various_data_types_output="""functools[{
  "name": "test_function",
  "arguments": {
    "string_field": "hello",
    "int_field": 42,
    "float_field": 3.14,
    "bool_field": true,
    "null_field": null,
    "array_field": ["a", "b", "c"],
    "object_field": {"nested": "value"},
    "empty_array": [],
    "empty_object": {}
  }
}]""",
            empty_arguments_output='functools[{"name": "refresh", "arguments": {}}]',
            surrounding_text_output="""Let me check the weather for you.
functools[{"name": "get_weather", "arguments": {"city": "Tokyo"}}]
Would you like to know more?""",
            escaped_strings_output="""functools[{
  "name": "test_function",
  "arguments": {
    "quoted": "He said \\"hello\\"",
    "path": "C:\\\\Users\\\\file.txt",
    "newline": "line1\\nline2",
    "unicode": "emoji: 🎉"
  }
}]""",
            malformed_input_outputs=[
                'functools[{"name": "func", "arguments": {',
                'functools[{"name": "func", "arguments": "not a dict"}]',
                'functools{"name": "func"}',  # Missing brackets
                'functools[{"name": "func"}]',  # Missing arguments/parameters
                "functools[] This is just text",  # Empty functools
                "functools[ This is just text ]",  # functools with invalid JSON
            ],
            # Expected results
            single_tool_call_expected_name="get_weather",
            single_tool_call_expected_args={"city": "Tokyo"},
            # Phi-4 Mini strips content when tool calls present
            single_tool_call_expected_content=None,
            parallel_tool_calls_count=2,
            parallel_tool_calls_names=["get_weather", "get_time"],
            parallel_tool_calls_expected_content=None,
            # xfail markers
            xfail_nonstreaming={
                "test_various_data_types": (
                    "Phi4MiniJsonToolParser regex has nesting limitations "
                    "with nested objects"
                ),
                "test_malformed_input": (
                    "Phi4MiniJsonToolParser incorrectly sets "
                    "tools_called=True on empty array"
                ),
            },
        )


def _chunks(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def _stream(tool_parser, chunks: list[str]):
    """Stream `chunks` and release anything held back at the end of the stream."""
    result = run_tool_extraction_streaming(
        tool_parser, chunks, assert_one_tool_per_delta=False
    )
    flushed = tool_parser.finish_streaming()
    if flushed is not None:
        result.append_delta(flushed)
    return result


CHUNK_SIZES = [1, 2, 5, 1000]

NUMBER_ARGUMENTS = [
    '{"tol": 0.00001}',
    '{"x": 1e5, "y": 1E-7, "z": 1e+5}',
    '{"a": -0, "b": -0.0, "c": 1.0, "d": 1.10, "e": 1.50}',
    '{"big": 12345678901234567890123, "f": 123456789012345678.0}',
    '{"x": 1e400, "y": -1e400}',
    '{"a": "s", "n": 0.00001}',
    '{"n": 0.00001, "a": 1}',
    '{"v": [0.00001, 1e5, 2.50], "w": [[1.0], [3.10]]}',
    '{"o": {"p": {"q": 0.00001}}}',
    "[1.0, 0.00001]",
    '{"s": "1e-05 0.00001 1.0", "t": "12", "1e5": 1e5}',
    '{"a": true, "b": false, "c": null, "d": 2.50}',
    '{"u": "\\u00e9\\ud83d\\ude00", "q": "\\"x\\\\", "n": 1e-7}',
    '{"s": "日本語 😀", "日本": 0.00001}',
    '{\n  "a" : 1.50 ,\n  "b" :[ 1 , 2.0 ]  }',
]


def _call(arguments: str) -> str:
    return 'functools[{"name": "f", "arguments": ' + arguments


def _dumped(arguments: str) -> str:
    return json.dumps(json.loads(arguments), ensure_ascii=False)


class TestPhi4MiniStreaming:
    @pytest.fixture
    def tool_parser(self, default_tokenizer: TokenizerLike):
        return ToolParserManager.get_tool_parser("phi4_mini_json")(default_tokenizer)

    @pytest.mark.parametrize("size", CHUNK_SIZES)
    @pytest.mark.parametrize(
        "text",
        [
            "Hello there.",
            "functools are cool",
            "functional programming",
            "A [list] of items",
            "Have fun",
            "f",
            "functools",
        ],
    )
    def test_plain_text_is_streamed_unchanged(self, tool_parser, text, size):
        result = _stream(tool_parser, _chunks(text, size))

        assert result.other_content == text
        assert result.tool_calls == []

    def test_partial_marker_is_held_back_until_resolved(self, tool_parser):
        call = 'functools[{"name": "f", "arguments": {"a": 1}}]'
        result = _stream(tool_parser, ["Sure functo", call[len("functo") :]])

        assert result.other_content == "Sure "
        assert [c.function.name for c in result.tool_calls] == ["f"]

    @pytest.mark.parametrize("size", CHUNK_SIZES)
    def test_parallel_calls_with_nested_arrays_and_brackets_in_strings(
        self, tool_parser, size
    ):
        first = {"xs": [1, [2, 3]], "s": "x]y", "u": '日本 "q"'}
        second = {"k": "日本語 😀\n"}
        text = "functools[{}, {}]".format(
            json.dumps({"name": "a", "arguments": first}),
            json.dumps({"name": "b", "parameters": second}),
        )
        result = _stream(tool_parser, _chunks(text, size))

        assert result.other_content == ""
        assert [c.function.name for c in result.tool_calls] == ["a", "b"]
        assert len({c.id for c in result.tool_calls}) == 2
        assert json.loads(result.tool_calls[0].function.arguments) == first
        assert json.loads(result.tool_calls[1].function.arguments) == second

    @pytest.mark.parametrize("size", CHUNK_SIZES)
    def test_content_before_call_is_streamed(self, tool_parser, size):
        text = 'Let me check.\nfunctools[{"name": "f", "arguments": {"a": "b"}}]'
        result = _stream(tool_parser, _chunks(text, size))

        assert result.other_content == "Let me check.\n"
        assert result.tool_calls[0].function.arguments == '{"a": "b"}'

    @pytest.mark.parametrize("size", CHUNK_SIZES)
    def test_call_without_arguments_streams_empty_object(self, tool_parser, size):
        result = _stream(tool_parser, _chunks('functools[{"name": "refresh"}]', size))

        assert result.tool_calls[0].function.name == "refresh"
        assert result.tool_calls[0].function.arguments == "{}"

    def test_truncated_call_is_completed_by_remaining_unstreamed_args(
        self, tool_parser
    ):
        text = 'functools[{"name": "f", "arguments": {"a": "bcd", "n": 12'
        result = _stream(tool_parser, _chunks(text, 3))

        streamed = result.tool_calls[0].function.arguments
        remaining = tool_parser.get_remaining_unstreamed_args()
        assert json.loads(streamed + remaining) == {"a": "bcd", "n": 12}

    @pytest.mark.parametrize("size", CHUNK_SIZES)
    @pytest.mark.parametrize("arguments", NUMBER_ARGUMENTS)
    def test_streamed_arguments_equal_non_streaming_arguments(
        self, tool_parser, arguments, size
    ):
        text = _call(arguments) + "}]"
        result = _stream(tool_parser, _chunks(text, size))

        assert result.tool_calls[0].function.arguments == _dumped(arguments)

    @pytest.mark.parametrize("arguments", NUMBER_ARGUMENTS[:4] + NUMBER_ARGUMENTS[-2:])
    def test_streamed_arguments_do_not_depend_on_where_the_text_is_cut(
        self, tool_parser, arguments
    ):
        text = _call(arguments) + "}]"
        for cut in range(1, len(text)):
            result = _stream(tool_parser, [text[:cut], text[cut:]])

            assert result.tool_calls[0].function.arguments == _dumped(arguments), cut

    @pytest.mark.parametrize("size", CHUNK_SIZES)
    def test_parallel_calls_stream_each_number_in_its_final_form(
        self, tool_parser, size
    ):
        first, second = '{"tol": 0.00001}', '{"big": 1e400, "xs": [1.50, 2e5]}'
        text = (
            'functools[{"name": "a", "arguments": '
            + first
            + '}, {"name": "b", "arguments": '
            + second
            + "}]"
        )
        result = _stream(tool_parser, _chunks(text, size))

        assert [c.function.arguments for c in result.tool_calls] == [
            _dumped(first),
            _dumped(second),
        ]

    @pytest.mark.parametrize("size", CHUNK_SIZES)
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ('{"tol": 0.00001', {"tol": 1e-05}),
            ('{"a": "x", "n": 12', {"a": "x", "n": 12}),
            ('{"n": 1e', {"n": 1}),
            ('{"n": 1.5, "xs": [1, 2.50', {"n": 1.5, "xs": [1, 2.5]}),
            ('{"n": 7}}, {"name": "g", "arguments": {"m": 0.5', {"m": 0.5}),
        ],
    )
    def test_call_truncated_inside_a_number_keeps_what_was_written(
        self, tool_parser, text, expected, size
    ):
        result = _stream(tool_parser, _chunks(_call(text), size))

        streamed = result.tool_calls[-1].function.arguments
        remaining = tool_parser.get_remaining_unstreamed_args()
        assert json.loads(streamed + remaining) == expected

    @pytest.mark.parametrize("size", CHUNK_SIZES)
    @pytest.mark.parametrize(
        "text",
        [
            "functools[ This is just text ]",
            'functools{"name": "f"}',
            "functools[1, 2]",
            'functools[{"name": 5}]',
        ],
    )
    def test_malformed_payload_does_not_raise_or_call(self, tool_parser, text, size):
        result = _stream(tool_parser, _chunks(text, size))

        assert result.tool_calls == []
