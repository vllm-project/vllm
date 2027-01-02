# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from unittest.mock import MagicMock, patch

import pytest

import vllm.envs as envs
from tests.tool_parsers.common_tests import (
    ToolParserTestConfig,
    ToolParserTests,
)
from tests.tool_parsers.utils import (
    run_tool_extraction,
    run_tool_extraction_nonstreaming,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.tokenizers import TokenizerLike, get_tokenizer
from vllm.tool_parsers.deepseekv3_tool_parser import DeepSeekV3ToolParser
from vllm.tool_parsers.deepseekv31_tool_parser import DeepSeekV31ToolParser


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


_TOOL_CALLS_BEGIN = "<｜tool▁calls▁begin｜>"
_TOOL_CALLS_END = "<｜tool▁calls▁end｜>"
_TOOL_CALL_BEGIN = "<｜tool▁call▁begin｜>"
_TOOL_CALL_END = "<｜tool▁call▁end｜>"
_TOOL_SEP = "<｜tool▁sep｜>"


@pytest.fixture(
    params=[
        pytest.param((DeepSeekV3ToolParser, "function", "get_weather", "x"), id="v3"),
        pytest.param((DeepSeekV31ToolParser, "foo", '{"x":1}', "0"), id="v31"),
    ]
)
def timeout_case(request):
    parser_cls, name, suffix, delta = request.param
    tokenizer = MagicMock()
    tokenizer.get_vocab.return_value = {
        _TOOL_CALLS_BEGIN: 1,
        _TOOL_CALLS_END: 2,
        _TOOL_CALL_BEGIN: 3,
        _TOOL_CALL_END: 4,
    }
    prefix = f"{_TOOL_CALLS_BEGIN}{_TOOL_CALL_BEGIN}{name}{_TOOL_SEP}"
    return parser_cls(tokenizer), prefix, prefix + suffix, delta


def _timeout_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(messages=[], model="test-model")


def test_regex_timeout_treated_as_no_tool_call(timeout_case):
    parser, _, _, _ = timeout_case
    model_output = f"{_TOOL_CALLS_BEGIN}{_TOOL_CALL_BEGIN}incomplete"
    mock_regex = MagicMock()
    mock_regex.findall.side_effect = TimeoutError("Regex timeout")

    with patch.object(parser, "tool_call_regex", mock_regex):
        result = parser.extract_tool_calls(model_output, _timeout_request())

    assert result.tools_called is False
    assert result.tool_calls == []
    assert result.content == model_output
    mock_regex.findall.assert_called_once()
    assert (
        mock_regex.findall.call_args.kwargs["timeout"]
        == envs.VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS
    )


def test_streaming_portion_regex_timeout_skips_delta(timeout_case):
    parser, _, current_text, _ = timeout_case
    mock_regex = MagicMock()
    mock_regex.match.side_effect = TimeoutError("Regex timeout")
    token_ids = [1, 3]

    with patch.object(parser, "stream_tool_call_portion_regex", mock_regex):
        result = parser.extract_tool_calls_streaming(
            current_text,
            current_text,
            "",
            token_ids,
            token_ids,
            [],
            _timeout_request(),
        )

    assert result is None
    mock_regex.match.assert_called_once()
    assert (
        mock_regex.match.call_args.kwargs["timeout"]
        == envs.VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS
    )


def test_streaming_name_regex_timeout_skips_delta(timeout_case):
    parser, current_text, _, _ = timeout_case
    portion_regex = MagicMock()
    portion_regex.match.return_value = None
    name_regex = MagicMock()
    name_regex.match.side_effect = TimeoutError("Regex timeout")
    token_ids = [1, 3]

    with (
        patch.object(parser, "stream_tool_call_portion_regex", portion_regex),
        patch.object(parser, "stream_tool_call_name_regex", name_regex),
    ):
        result = parser.extract_tool_calls_streaming(
            current_text,
            current_text,
            "",
            token_ids,
            token_ids,
            [],
            _timeout_request(),
        )

    assert result is None
    name_regex.match.assert_called_once()
    assert (
        name_regex.match.call_args.kwargs["timeout"]
        == envs.VLLM_TOOL_PARSE_REGEX_TIMEOUT_SECONDS
    )


def test_streaming_regex_timeout_is_not_retried_on_later_delta(timeout_case):
    parser, _, current_text, delta = timeout_case
    mock_regex = MagicMock()
    mock_regex.match.side_effect = TimeoutError("Regex timeout")
    token_ids = [1, 3]
    later_text = current_text + delta
    text_token_ids = [5]

    with patch.object(parser, "stream_tool_call_portion_regex", mock_regex):
        first = parser.extract_tool_calls_streaming(
            current_text,
            current_text,
            "",
            token_ids,
            token_ids,
            [],
            _timeout_request(),
        )
        second = parser.extract_tool_calls_streaming(
            current_text,
            later_text,
            delta,
            token_ids,
            token_ids + text_token_ids,
            text_token_ids,
            _timeout_request(),
        )

    assert first is None
    assert second is None
    mock_regex.match.assert_called_once()
