# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from tests.tool_parsers.common_tests import (
    ToolParserTestConfig,
    ToolParserTests,
)
from tests.tool_parsers.utils import (
    run_tool_extraction,
    run_tool_extraction_nonstreaming,
    run_tool_extraction_streaming,
    split_string_into_token_deltas,
)
from vllm.tokenizers import TokenizerLike, get_tokenizer


class TestDeepSeekV3ToolParser(ToolParserTests):
    @pytest.fixture(scope="class")
    def tokenizer(self) -> TokenizerLike:
        return get_tokenizer("deepseek-ai/DeepSeek-V3")

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        return ToolParserTestConfig(
            parser_name="deepseek_v3",
            # Test data
            no_tool_calls_output=(
                "How can I help you today? I can check weather for you."
            ),
            single_tool_call_output="""<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather
```json
{"city": "Tokyo", "unit": "celsius"}
```<｜tool▁call▁end｜><｜tool▁calls▁end｜>""",
            parallel_tool_calls_output="""<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather
```json
{"city": "Tokyo", "unit": "celsius"}
```<｜tool▁call▁end｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>search_hotels
```json
{"location": "Tokyo", "check_in": "2025-01-15"}
```<｜tool▁call▁end｜><｜tool▁calls▁end｜>""",
            various_data_types_output=(
                """<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>test_function
```json
"""
                """{"string_field": "hello", "int_field": 42, "float_field": 3.14, """
                """"bool_field": true, "null_field": null, """
                """"array_field": ["a", "b", "c"], """
                """"object_field": {"nested": "value"}, """
                """"empty_array": [], "empty_object": {}}
```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"""
            ),
            empty_arguments_output="""<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_current_time
```json
{}
```<｜tool▁call▁end｜><｜tool▁calls▁end｜>""",
            surrounding_text_output=(
                """Let me check the weather for you."""
                """<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather
```json
{"city": "Paris"}
```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"""
            ),
            escaped_strings_output=(
                """<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>send_message
```json
"""
                """{"text": "He said \\"hello\\"", "path": "C:\\\\Users\\\\file", """
                """"newline": "line1\\nline2"}
```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"""
            ),
            malformed_input_outputs=[
                """<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather
```json
{"city": "Tokyo"
```<｜tool▁call▁end｜><｜tool▁calls▁end｜>""",
                """<｜tool▁calls▁begin｜>function<｜tool▁sep｜>get_weather
```json
{"city": "Tokyo"}
```<｜tool▁calls▁end｜>""",
            ],
            # Expected results
            single_tool_call_expected_name="get_weather",
            single_tool_call_expected_args={"city": "Tokyo", "unit": "celsius"},
            single_tool_call_expected_content=None,
            parallel_tool_calls_count=2,
            parallel_tool_calls_names=["get_weather", "search_hotels"],
            # xfail markers
            xfail_streaming={},
            xfail_nonstreaming={},
        )

    def test_multiline_json_arguments(self, tool_parser, streaming: bool):
        # The model may pretty-print the JSON arguments over several lines.
        weather = {"city": "Tokyo", "unit": "celsius"}
        hotels = {"location": "Tokyo", "check_in": "2025-01-15"}
        model_output = (
            "<｜tool▁calls▁begin｜>"
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
            f"```json\n{json.dumps(weather, indent=2)}\n```<｜tool▁call▁end｜>"
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>search_hotels\n"
            f"```json\n{json.dumps(hotels, indent=2)}\n```<｜tool▁call▁end｜>"
            "<｜tool▁calls▁end｜>"
        )

        _, tool_calls = run_tool_extraction(
            tool_parser, model_output, streaming=streaming
        )

        assert [call.function.name for call in tool_calls] == [
            "get_weather",
            "search_hotels",
        ]
        assert [json.loads(call.function.arguments) for call in tool_calls] == [
            weather,
            hotels,
        ]

    @pytest.mark.parametrize("streaming", [False, True])
    def test_preserves_text_after_tool_call(
        self,
        tool_parser,
        streaming: bool,
    ) -> None:
        model_output = (
            "let me check the weather."
            "<｜tool▁calls▁begin｜>"
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
            "```json\n"
            '{"city": "Paris"}\n'
            "```<｜tool▁call▁end｜>"
            "<｜tool▁calls▁end｜>"
            "It is 30 degrees."
        )

        content, tool_calls = run_tool_extraction(
            tool_parser,
            model_output,
            streaming=streaming,
        )

        assert content == "let me check the weather.It is 30 degrees."
        assert len(tool_calls) == 1
        assert tool_calls[0].function.name == "get_weather"
        assert tool_calls[0].function.arguments == '{"city": "Paris"}'

    def test_malformed_input_preserves_content(
        self, tool_parser, test_config: ToolParserTestConfig
    ):
        # This fixture contains the outer marker but no complete tool-call match.
        malformed_input = test_config.malformed_input_outputs[1]
        extracted = run_tool_extraction_nonstreaming(tool_parser, malformed_input)

        assert extracted.tools_called is False
        assert extracted.tool_calls == []
        assert extracted.content == malformed_input

    @pytest.mark.parametrize("chunk_size", [3, 5])
    @pytest.mark.parametrize(
        "args",
        [
            {"x": 12345},
            {"x": 1, "y": 22},
            {"x": "text"},
            {"x": [1, 2, 3]},
        ],
    )
    @pytest.mark.parametrize("indent", [None, 2])
    def test_streaming_multi_token_deltas_keep_argument_tail(
        self, tool_parser, tokenizer, args, indent, chunk_size
    ):
        # Several tokens of the last arguments can arrive in the same delta as
        # the tool call end token. None of the arguments may be dropped.
        model_output = (
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>foo\n"
            f"```json\n{json.dumps(args, indent=indent)}\n```"
            "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
        )
        token_deltas = split_string_into_token_deltas(tokenizer, model_output)
        deltas = [
            "".join(token_deltas[i : i + chunk_size])
            for i in range(0, len(token_deltas), chunk_size)
        ]

        reconstructor = run_tool_extraction_streaming(
            tool_parser, deltas, assert_one_tool_per_delta=False
        )

        assert len(reconstructor.tool_calls) == 1
        assert reconstructor.tool_calls[0].function.name == "foo"
        assert json.loads(reconstructor.tool_calls[0].function.arguments) == args
