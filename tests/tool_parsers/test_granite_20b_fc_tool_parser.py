# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.tool_parsers.common_tests import (
    ToolParserTestConfig,
    ToolParserTests,
)
from tests.tool_parsers.utils import run_tool_extraction_streaming
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest


class TestGranite20bFcToolParser(ToolParserTests):
    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        return ToolParserTestConfig(
            parser_name="granite-20b-fc",
            # Test data
            no_tool_calls_output="This is a regular response without any tool calls.",
            single_tool_call_output=(
                '<function_call> {"name": "get_weather", '
                '"arguments": {"city": "Tokyo"}}'
            ),
            parallel_tool_calls_output=(
                '<function_call> {"name": "get_weather", '
                '"arguments": {"city": "Tokyo"}}\n'
                '<function_call> {"name": "get_time", '
                '"arguments": {"timezone": "Asia/Tokyo"}}'
            ),
            various_data_types_output="""<function_call> {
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
}""",
            empty_arguments_output=(
                '<function_call> {"name": "refresh", "arguments": {}}'
            ),
            allow_empty_or_json_empty_args=False,
            surrounding_text_output="""Let me check the weather for you.
<function_call> {"name": "get_weather", "arguments": {"city": "Tokyo"}}""",
            escaped_strings_output="""<function_call> {
  "name": "test_function",
  "arguments": {
    "quoted": "He said \\"hello\\"",
    "path": "C:\\\\Users\\\\file.txt",
    "newline": "line1\\nline2",
    "unicode": "emoji: 🎉"
  }
}""",
            malformed_input_outputs=[
                '<function_call> {"name": "func", "arguments": {',
                '<function_call> [{"name": "func", "arguments": {}}]',
                '{"name": "func", "arguments": {}}',
                '<function_call> {"name": 123}',
            ],
            # Expected results
            single_tool_call_expected_name="get_weather",
            single_tool_call_expected_args={"city": "Tokyo"},
            single_tool_call_expected_content=None,
            parallel_tool_calls_count=2,
            parallel_tool_calls_names=["get_weather", "get_time"],
            # xfail markers
            xfail_streaming={
                "test_surrounding_text": (
                    "Granite 20B FC streaming requires <function_call> at start"
                ),
            },
            xfail_nonstreaming={},
        )

    def test_streaming_empty_arguments_closing_with_next_call(self, tool_parser):
        """`{}` closing in the chunk that starts the next call is still streamed."""
        chunks = [
            '<function_call> {"name": "re',
            'fresh", ',
            '"arguments": {}} <function_call> {"name": "get_weather", ',
            '"arguments": {"city": "Tokyo"}}',
        ]
        result = run_tool_extraction_streaming(
            tool_parser, chunks, assert_one_tool_per_delta=False
        )
        assert result.tool_calls[0].function.name == "refresh"
        assert result.tool_calls[0].function.arguments == "{}"

    def test_streaming_skips_arguments_for_unnamed_call(self, tool_parser):
        """Never stream arguments for a call whose name was not sent."""
        request = ChatCompletionRequest(model="test", messages=[])
        chunks = [
            '<function_call> {"na',
            (
                'me": "refresh", "arguments": {}} '
                '<function_call> {"name": "get_weather", '
            ),
            '"arguments": {"city": "Tokyo"}}',
        ]
        named, text = set(), ""
        for chunk in chunks:
            delta = tool_parser.extract_tool_calls_streaming(
                text, text + chunk, chunk, [], [], [], request
            )
            text += chunk
            for call in delta.tool_calls if delta else []:
                if call.function and call.function.name:
                    named.add(call.index)
                assert call.index in named
