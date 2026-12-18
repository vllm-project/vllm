# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from unittest.mock import MagicMock

import pytest

from tests.tool_parsers.common_tests import (
    ToolParserTestConfig,
    ToolParserTests,
)
from tests.tool_parsers.utils import (
    run_tool_extraction,
    run_tool_extraction_streaming,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
)
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.internlm2_tool_parser import Internlm2ToolParser

# The shared suite asserts that the calls in its model outputs are extracted, so
# the parser has to know those tools; an unregistered name is text, not a call.
INTERNLM2_TEST_TOOLS = [
    ChatCompletionToolsParam(
        function=FunctionDefinition(name=name, parameters={"type": "object"})
    )
    for name in ("get_weather", "test_function", "refresh")
]


class TestInternLM2ToolParser(ToolParserTests):
    @pytest.fixture
    def tokenizer(
        self, default_tokenizer: TokenizerLike, monkeypatch: pytest.MonkeyPatch
    ) -> TokenizerLike:
        """Add some internlm2 specific tokens to the default vocab."""
        tokenizer_vocab = default_tokenizer.get_vocab()
        tokenizer_vocab.update(
            {
                "<|action_start|>": 92540,
                "<|plugin|>": 92541,
                "<|action_end|>": 92542,
            }
        )
        monkeypatch.setattr(
            default_tokenizer, "get_vocab", MagicMock(return_value=tokenizer_vocab)
        )
        return default_tokenizer

    @pytest.fixture
    def tool_parser(
        self, test_config: ToolParserTestConfig, tokenizer: TokenizerLike
    ) -> Internlm2ToolParser:
        return Internlm2ToolParser(tokenizer, INTERNLM2_TEST_TOOLS)

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        return ToolParserTestConfig(
            parser_name="internlm",
            # Test data
            no_tool_calls_output="This is a regular response without any tool calls.",
            single_tool_call_output=(
                '<|action_start|><|plugin|>{"name": "get_weather", '
                '"parameters": {"city": "Tokyo"}}<|action_end|>'
            ),
            # InternLM2 doesn't support parallel calls
            parallel_tool_calls_output=(
                '<|action_start|><|plugin|>{"name": "get_weather", '
                '"parameters": {"city": "Tokyo"}}<|action_end|>'
            ),
            various_data_types_output="""<|action_start|><|plugin|>{
  "name": "test_function",
  "parameters": {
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
}<|action_end|>""",
            empty_arguments_output=(
                '<|action_start|><|plugin|>{"name": "refresh", '
                '"parameters": {}}<|action_end|>'
            ),
            surrounding_text_output=(
                "Let me check the weather for you. "
                '<|action_start|><|plugin|>{"name": "get_weather", '
                '"parameters": {"city": "Tokyo"}}<|action_end|>'
            ),
            escaped_strings_output="""<|action_start|><|plugin|>{
  "name": "test_function",
  "parameters": {
    "quoted": "He said \\"hello\\"",
    "path": "C:\\\\Users\\\\file.txt",
    "newline": "line1\\nline2",
    "unicode": "emoji: 🎉"
  }
}<|action_end|>""",
            malformed_input_outputs=[
                '<|action_start|><|plugin|>{"name": "func", "parameters": {',
                (
                    '<|action_start|><|plugin|>{"name": "func", '
                    '"parameters": "not a dict"}<|action_end|>'
                ),
                "<|action_start|><|plugin|>not json<|action_end|>",
                "<|action_start|><|plugin|>",
                '<|action_start|>{"name": "func"}',
            ],
            # Expected results
            single_tool_call_expected_name="get_weather",
            single_tool_call_expected_args={"city": "Tokyo"},
            single_tool_call_expected_content=None,
            parallel_tool_calls_count=1,  # InternLM2 only supports single tool calls
            parallel_tool_calls_names=["get_weather"],
            # Parser-specific settings
            allow_empty_or_json_empty_args=True,
            # xfail markers
            xfail_streaming={
                "test_single_tool_call_simple_args": (
                    "InternLM2 streaming not fully implemented"
                ),
                "test_parallel_tool_calls": (
                    "InternLM2 streaming not fully implemented"
                ),
                "test_various_data_types": (
                    "InternLM2 streaming not fully implemented"
                ),
                "test_empty_arguments": ("InternLM2 streaming not fully implemented"),
                "test_surrounding_text": ("InternLM2 streaming not fully implemented"),
                "test_escaped_strings": ("InternLM2 streaming not fully implemented"),
                "test_streaming_reconstruction": (
                    "InternLM2 streaming parser returns '<|action_start|' as "
                    "content instead of None - streaming/non-streaming inconsistency"
                ),
            },
        )


def test_streaming_arguments_in_single_delta(
    default_tokenizer: TokenizerLike, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Arguments arriving whole in one delta must not be dropped."""
    tokenizer_vocab = default_tokenizer.get_vocab()
    tokenizer_vocab.update(
        {
            "<|action_start|>": 92540,
            "<|plugin|>": 92541,
            "<|action_end|>": 92542,
        }
    )
    monkeypatch.setattr(
        default_tokenizer, "get_vocab", MagicMock(return_value=tokenizer_vocab)
    )
    parser = Internlm2ToolParser(default_tokenizer)

    deltas = [
        '<|action_start|><|plugin|>{"name": "get_weather"',
        ', "parameters": {"city": "Dallas", "state": "TX"}}<|action_end|>',
    ]

    streamed = ""
    current_text = ""
    for delta_text in deltas:
        previous_text = current_text
        current_text += delta_text
        delta_message = parser.extract_tool_calls_streaming(
            previous_text=previous_text,
            current_text=current_text,
            delta_text=delta_text,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=None,
        )
        if delta_message and delta_message.tool_calls:
            assert delta_message.tool_calls[0].function is not None
            arguments = delta_message.tool_calls[0].function.arguments
            if arguments:
                streamed += arguments

    assert json.loads(streamed) == {"city": "Dallas", "state": "TX"}


@pytest.mark.parametrize(
    "arguments_deltas",
    [
        ['{"location": "Beijing', '", "days": 3}}<|action_end|>'],
        [*'{"location": "Beijing", "days": 3}}', "<|action_end|>"],
    ],
    ids=["split_inside_string", "char_by_char"],
)
def test_streaming_arguments_match_final_arguments(
    default_tokenizer: TokenizerLike, arguments_deltas: list[str]
) -> None:
    """Streamed argument deltas must add up to the final arguments, wherever
    the chunk boundaries fall."""
    parser = Internlm2ToolParser(default_tokenizer)
    deltas = [
        '<|action_start|><|plugin|>{"name": "get_weather", "parameters": ',
        *arguments_deltas,
    ]

    reconstructor = run_tool_extraction_streaming(parser, deltas)

    assert len(reconstructor.tool_calls) == 1
    streamed = reconstructor.tool_calls[0].function.arguments
    streamed += parser.get_remaining_unstreamed_args()
    assert streamed == '{"location": "Beijing", "days": 3}'


TRUNCATED_TOOL_CALL_OUTPUT = (
    "Let me check.<|action_start|><|plugin|>\n"
    '{"name": "get_weather", "parameters": {"ci'
)


def test_truncated_tool_call_returns_text(
    default_tokenizer: TokenizerLike,
) -> None:
    """A call cut off by max_tokens must not raise: the output comes back as
    content with no tool calls, so the response keeps finish_reason length."""
    parser = Internlm2ToolParser(default_tokenizer, INTERNLM2_TEST_TOOLS)
    request = ChatCompletionRequest(messages=[], model="test-model")

    result = parser.extract_tool_calls(TRUNCATED_TOOL_CALL_OUTPUT, request)

    assert not result.tools_called
    assert result.tool_calls == []
    assert result.content == TRUNCATED_TOOL_CALL_OUTPUT


def test_truncated_tool_call_keeps_the_text_streaming_also_keeps(
    default_tokenizer: TokenizerLike,
) -> None:
    """A cut-off call is dropped on both paths, and both keep the leading text.

    The streaming path emits a partial ``<|action_start|>`` prefix as content
    before it can see the whole marker. That leak is on main for complete calls
    too, and the shared suite already xfails it as
    ``test_streaming_reconstruction``, so compare the shared prefix rather than
    an exact string.
    """
    parser = Internlm2ToolParser(default_tokenizer, INTERNLM2_TEST_TOOLS)
    request = ChatCompletionRequest(messages=[], model="test-model")

    streamed_content, streamed_calls = run_tool_extraction(
        parser, TRUNCATED_TOOL_CALL_OUTPUT, request, streaming=True
    )
    content, tool_calls = run_tool_extraction(
        parser, TRUNCATED_TOOL_CALL_OUTPUT, request, streaming=False
    )

    assert streamed_content is not None
    assert streamed_content.startswith("Let me check.")
    assert content is not None
    assert content.startswith(streamed_content)
    # A truncated call has incomplete arguments, so neither path emits a call.
    assert tool_calls == []
    assert streamed_calls == []


def test_complete_tool_call_still_parses(
    default_tokenizer: TokenizerLike,
) -> None:
    """The truncation fallback must not swallow calls that parse cleanly."""
    parser = Internlm2ToolParser(default_tokenizer, INTERNLM2_TEST_TOOLS)
    request = ChatCompletionRequest(messages=[], model="test-model")
    output = (
        '<|action_start|><|plugin|>{"name": "get_weather", '
        '"parameters": {"city": "Tokyo"}}<|action_end|>'
    )

    result = parser.extract_tool_calls(output, request)

    assert result.tools_called
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].function.name == "get_weather"
    assert json.loads(result.tool_calls[0].function.arguments) == {"city": "Tokyo"}


def test_call_without_registered_tools_returns_text(
    default_tokenizer: TokenizerLike,
) -> None:
    """With no tools registered the call is text, not a tool call."""
    parser = Internlm2ToolParser(default_tokenizer)
    request = ChatCompletionRequest(messages=[], model="test-model")
    output = (
        "Checking the weather."
        '<|action_start|><|plugin|>{"name": "get_weather", '
        '"parameters": {"city": "Tokyo"}}<|action_end|>'
    )

    result = parser.extract_tool_calls(output, request)

    assert not result.tools_called
    assert result.tool_calls == []
    assert result.content == "Checking the weather."
