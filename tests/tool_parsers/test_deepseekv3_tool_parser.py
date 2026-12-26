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
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.parser_manager import ParserManager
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


@pytest.mark.parametrize("streaming", [False, True])
def test_r1_reasoning_then_tool_call(streaming: bool):
    """DeepSeek-R1-0528 pairs this parser with the `deepseek_r1` reasoning parser."""
    tokenizer = get_tokenizer("deepseek-ai/DeepSeek-R1-0528")
    output = (
        "<think>\nI need the weather.\n</think>\n\n"
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
        '```json\n{"city": "Tokyo"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
    )
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
    )
    parser_cls = ParserManager.get_parser(
        tool_parser_name="deepseek_v3",
        reasoning_parser_name="deepseek_r1",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    parser = parser_cls(tokenizer, request.tools)
    token_ids = tokenizer.encode(output, add_special_tokens=False)

    if streaming:
        deltas = [
            parser.parse_delta(
                tokenizer.decode([token_id]),
                [token_id],
                request,
                prompt_token_ids=[],
                finished=i == len(token_ids) - 1,
            )
            for i, token_id in enumerate(token_ids)
        ]
        reasoning = "".join(d.reasoning or "" for d in deltas if d)
        calls = [c.function for d in deltas if d for c in d.tool_calls or []]
        name = "".join(c.name or "" for c in calls)
        arguments = "".join(c.arguments or "" for c in calls)
    else:
        reasoning, _, tool_calls = parser.parse(
            output, request, enable_auto_tools=True, model_output_token_ids=token_ids
        )
        assert tool_calls is not None
        (call,) = tool_calls
        name, arguments = call.name, call.arguments

    assert reasoning == "\nI need the weather.\n"
    assert name == "get_weather"
    assert json.loads(arguments) == {"city": "Tokyo"}
