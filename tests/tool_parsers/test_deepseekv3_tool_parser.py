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
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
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

    @pytest.mark.parametrize(
        "value", ["plain text", "<｜tool▁call▁begin｜>"], ids=["plain", "literal"]
    )
    def test_literal_call_begin_in_arguments(
        self, tool_parser, streaming: bool, value: str
    ) -> None:
        # Each delta is tokenized separately. Split the value so a literal
        # marker is emitted as ordinary tokens, unlike a real call boundary.
        deltas = [
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>write_file\n```json\n",
            '{"path": "notes.txt", "text": "before ' + value[:-1],
            value[-1:] + ' after"}\n```',
            "<｜tool▁call▁end｜>",
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>read_file\n```json\n",
            '{"path": "notes.txt"}\n```',
            "<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        ]
        if streaming:
            result = run_tool_extraction_streaming(tool_parser, deltas)
        else:
            result = run_tool_extraction_nonstreaming(tool_parser, "".join(deltas))

        first, second = result.tool_calls
        assert first.function.name == "write_file"
        assert json.loads(first.function.arguments) == {
            "path": "notes.txt",
            "text": f"before {value} after",
        }
        assert second.function.name == "read_file"
        assert json.loads(second.function.arguments) == {"path": "notes.txt"}

    def test_open_call_after_complete_call_in_same_delta(self, tool_parser) -> None:
        deltas = [
            "<｜tool▁calls▁begin｜>",
            (
                "<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
                '```json\n{"city": "Paris"}\n```<｜tool▁call▁end｜>'
                "<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_time\n"
                '```json\n{"zone": "'
            ),
            'UTC"}\n```',
            "<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        ]

        result = run_tool_extraction_streaming(tool_parser, deltas)
        last = result.tool_calls[-1].function
        assert last.name == "get_time"
        assert json.loads(last.arguments) == {"zone": "UTC"}

    @pytest.mark.parametrize(
        "preamble, buffered",
        [
            ([], 1),
            (
                [
                    "Example <｜",
                    "tool▁calls▁begin｜><｜",
                    "tool▁call▁begin｜>function<｜tool▁sep｜>demo\n",
                ],
                20,
            ),
        ],
        ids=["partial-call-marker", "partial-list-marker"],
    )
    def test_buffered_call_begin(
        self, tool_parser, tokenizer: TokenizerLike, preamble: list[str], buffered: int
    ) -> None:
        # Stop strings hold back up to len(stop) - 1 characters, even across
        # special tokens whose IDs have already been delivered.
        request = ChatCompletionRequest(
            messages=[], model="test-model", stop=["X" * (buffered + 1)]
        )
        parts = [*preamble, "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>"]
        start = "".join(parts)
        header = 'function<｜tool▁sep｜>get_weather\n```json\n{"city": "Paris"}'
        ids = [
            token
            for part in parts
            for token in tokenizer.encode(part, add_special_tokens=False)
        ]
        more_ids = tokenizer.encode(header, add_special_tokens=False)
        first = start[:-buffered]
        second = (start + header)[:-buffered]
        delta = tool_parser.extract_tool_calls_streaming(
            "", first, first, [], ids, ids, request
        )
        assert delta is None
        delta = tool_parser.extract_tool_calls_streaming(
            first,
            second,
            second[len(first) :],
            ids,
            ids + more_ids,
            more_ids,
            request,
        )
        assert delta is not None
        (call,) = delta.tool_calls
        assert call.index == 0
        assert call.function.name == "get_weather"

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
