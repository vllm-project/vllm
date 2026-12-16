# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.tool_parsers.common_tests import (
    ToolParserTestConfig,
    ToolParserTests,
)
from tests.tool_parsers.utils import run_tool_extraction_streaming
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.parser import ParserManager
from vllm.tool_parsers.granite_20b_fc_tool_parser import Granite20bFCToolParser

TOOLS = [
    ChatCompletionToolsParam(type="function", function={"name": name})
    for name in ("get_weather", "get_time", "test_function", "refresh")
]


class TestGranite20bFcToolParser(ToolParserTests):
    @pytest.fixture
    def tool_parser(self, tokenizer):
        return Granite20bFCToolParser(tokenizer, TOOLS)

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
        )

    def test_streaming_marker_after_partial_match(self, tool_parser):
        result = run_tool_extraction_streaming(
            tool_parser,
            [
                "Use <fun",
                "ctions>\n<function_call> {",
                '"name": "get_weather", ',
                '"arguments": {"city": "Tokyo"}}',
            ],
        )
        assert result.other_content == "Use <functions>\n"
        (call,) = result.tool_calls
        assert call.function.name == "get_weather"
        assert call.function.arguments == '{"city": "Tokyo"}'

    @pytest.mark.parametrize(
        ("text", "choice"),
        [
            ("Type <fun", "auto"),
            ("Use <function_call> as a marker.", "auto"),
            ('<function_call> {"name": "refresh", "arguments": {}}', "none"),
        ],
    )
    def test_literal_text(self, tokenizer, text, choice):
        cls = ParserManager.get_parser(
            tool_parser_name="granite-20b-fc", enable_auto_tools=True
        )
        assert cls is not None
        parser = cls(tokenizer, TOOLS)
        request = ChatCompletionRequest(messages=[], tools=TOOLS, tool_choice=choice)
        delta = parser.parse_delta(
            text, [], request, prompt_token_ids=[], finished=True
        )
        assert delta and delta.content == text and not delta.tool_calls
