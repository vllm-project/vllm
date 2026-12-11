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
from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.internlm2_tool_parser import Internlm2ToolParser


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
            xfail_nonstreaming={
                "test_malformed_input": (
                    "InternLM2 parser raises JSONDecodeError on malformed JSON "
                    "instead of gracefully handling it"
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


def _apply_delta(
    parser: Internlm2ToolParser, previous_text: str, delta_text: str
) -> tuple[str, DeltaMessage | None]:
    current_text = previous_text + delta_text
    delta_message = parser.extract_tool_calls_streaming(
        previous_text=previous_text,
        current_text=current_text,
        delta_text=delta_text,
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
        request=ChatCompletionRequest(messages=[], model="test-model"),
    )
    return current_text, delta_message


def test_single_delta_complete_tool_call_emits_name_and_arguments(
    default_tokenizer: TokenizerLike,
) -> None:
    """A complete tool call in one delta must stream name and full arguments."""
    parser = Internlm2ToolParser(default_tokenizer)
    delta_text = (
        '<|action_start|><|plugin|>{"name": "get_weather", '
        '"parameters": {"city": "Tokyo"}}<|action_end|>'
    )

    _, delta_message = _apply_delta(parser, "", delta_text)

    assert delta_message is not None
    assert delta_message.content is None
    assert len(delta_message.tool_calls) == 1
    tool_call = delta_message.tool_calls[0]
    assert tool_call.id is not None
    assert tool_call.index == 0
    assert tool_call.type == "function"
    function = tool_call.function
    assert function is not None
    assert function.name == "get_weather"
    assert function.arguments is not None
    assert json.loads(function.arguments) == {"city": "Tokyo"}


def test_single_delta_preceding_text_and_complete_tool_call(
    default_tokenizer: TokenizerLike,
) -> None:
    """Preceding text and a complete tool call in one delta must both be
    emitted in the same DeltaMessage."""
    parser = Internlm2ToolParser(default_tokenizer)
    preceding_text = "Sure, let me check."
    delta_text = (
        preceding_text
        + '<|action_start|><|plugin|>{"name": "get_weather", '
        + '"parameters": {"city": "Tokyo"}}<|action_end|>'
    )

    _, delta_message = _apply_delta(parser, "", delta_text)

    assert delta_message is not None
    assert delta_message.content == preceding_text
    assert len(delta_message.tool_calls) == 1
    tool_call = delta_message.tool_calls[0]
    assert tool_call.id is not None
    assert tool_call.index == 0
    assert tool_call.type == "function"
    function = tool_call.function
    assert function is not None
    assert function.name == "get_weather"
    assert function.arguments is not None
    assert json.loads(function.arguments) == {"city": "Tokyo"}


def test_single_delta_empty_parameters_emits_empty_arguments(
    default_tokenizer: TokenizerLike,
) -> None:
    """A complete tool call with "parameters": {} must stream arguments '{}'."""
    parser = Internlm2ToolParser(default_tokenizer)
    delta_text = (
        '<|action_start|><|plugin|>{"name": "refresh", "parameters": {}}<|action_end|>'
    )

    _, delta_message = _apply_delta(parser, "", delta_text)

    assert delta_message is not None
    assert delta_message.content is None
    assert len(delta_message.tool_calls) == 1
    tool_call = delta_message.tool_calls[0]
    assert tool_call.id is not None
    assert tool_call.index == 0
    assert tool_call.type == "function"
    function = tool_call.function
    assert function is not None
    assert function.name == "refresh"
    assert function.arguments == "{}"


def test_action_end_after_complete_json_does_not_resend_arguments(
    default_tokenizer: TokenizerLike,
) -> None:
    """A <|action_end|> arriving after complete JSON must not re-send
    arguments."""
    parser = Internlm2ToolParser(default_tokenizer)
    call_text = (
        '<|action_start|><|plugin|>{"name": "get_weather", '
        '"parameters": {"city": "Tokyo"}}'
    )

    current_text, first_message = _apply_delta(parser, "", call_text)
    _, second_message = _apply_delta(parser, current_text, "<|action_end|>")

    assert first_message is not None
    assert first_message.content is None
    assert len(first_message.tool_calls) == 1
    function = first_message.tool_calls[0].function
    assert function is not None
    assert function.name == "get_weather"
    first_arguments = function.arguments
    assert first_arguments == '{"city": "Tokyo"}'
    assert json.loads(first_arguments) == {"city": "Tokyo"}
    # No empty trailing DeltaToolCall for the <|action_end|> chunk.
    assert second_message is None


def test_single_delta_preceding_text_with_incomplete_json(
    default_tokenizer: TokenizerLike,
) -> None:
    """Preceding text in a single delta with incomplete JSON must be returned
    immediately as content; the tool call completes on later deltas."""
    parser = Internlm2ToolParser(default_tokenizer)
    preceding_text = "Let me check the weather."
    first_delta = preceding_text + '<|action_start|><|plugin|>{"name": "get_wea'

    current_text, first_message = _apply_delta(parser, "", first_delta)

    assert first_message is not None
    assert first_message.content == preceding_text
    assert first_message.tool_calls == []

    streamed_name = ""
    streamed_arguments = ""
    second_delta = 'ther", "parameters": {"city": "Tokyo"}}<|action_end|>'
    current_text, second_message = _apply_delta(parser, current_text, second_delta)
    assert second_message is not None
    assert second_message.content is None
    for message in (first_message, second_message):
        if message is None:
            continue
        for tool_call in message.tool_calls:
            function = tool_call.function
            if function is None:
                continue
            if function.name:
                streamed_name += function.name
            if function.arguments:
                streamed_arguments += function.arguments

    assert streamed_name == "get_weather"
    assert json.loads(streamed_arguments) == {"city": "Tokyo"}


def test_single_delta_without_parameters_emits_name_only(
    default_tokenizer: TokenizerLike,
) -> None:
    """A complete tool call with no parameters/arguments key must not emit
    arguments, and a later chunk must not create a contradiction."""
    parser = Internlm2ToolParser(default_tokenizer)
    call_text = '<|action_start|><|plugin|>{"name": "refresh"}'

    current_text, first_message = _apply_delta(parser, "", call_text)
    _, second_message = _apply_delta(parser, current_text, "<|action_end|>")

    assert first_message is not None
    assert first_message.content is None
    first_calls = first_message.tool_calls
    assert len(first_calls) == 1
    assert first_calls[0].id is not None
    assert first_calls[0].index == 0
    assert first_calls[0].type == "function"
    assert first_calls[0].function is not None
    assert first_calls[0].function.name == "refresh"
    assert first_calls[0].function.arguments is None
    # No contradiction or empty trailing chunk for the <|action_end|> delta.
    assert second_message is None


def test_single_delta_preceding_text_with_partial_parameters(
    default_tokenizer: TokenizerLike,
) -> None:
    """Preceding text + complete name + incomplete parameters in one delta:
    content and name returned together; a later delta adds arguments without
    re-sending content or name."""
    parser = Internlm2ToolParser(default_tokenizer)
    preceding_text = "Sure, let me check."
    first_delta = (
        preceding_text
        + '<|action_start|><|plugin|>{"name": "get_weather", "parameters": {"ci'
    )

    current_text, first_message = _apply_delta(parser, "", first_delta)

    assert first_message is not None
    assert first_message.content == preceding_text
    assert len(first_message.tool_calls) == 1
    first_call = first_message.tool_calls[0]
    assert first_call.id is not None
    assert first_call.index == 0
    assert first_call.type == "function"
    assert first_call.function is not None
    assert first_call.function.name == "get_weather"
    assert first_call.function.arguments is None

    second_delta = 'ty": "Tokyo"}}<|action_end|>'
    _, second_message = _apply_delta(parser, current_text, second_delta)

    assert second_message is not None
    assert second_message.content is None
    assert len(second_message.tool_calls) == 1
    second_call = second_message.tool_calls[0]
    assert second_call.id is None
    assert second_call.index == 0
    assert second_call.function is not None
    assert second_call.function.name is None
    assert second_call.function.arguments is not None
    assert json.loads(second_call.function.arguments) == {"city": "Tokyo"}


def test_single_delta_preceding_text_with_malformed_json(
    default_tokenizer: TokenizerLike,
) -> None:
    """Preceding text + malformed JSON start in one delta: content returned
    immediately (no tool calls); a later delta completes the tool call without
    duplicating content or self.position rewinding."""
    parser = Internlm2ToolParser(default_tokenizer)
    preceding_text = "Sure, let me check."
    first_delta = preceding_text + "<|action_start|><|plugin|>{"

    current_text, first_message = _apply_delta(parser, "", first_delta)

    assert first_message is not None
    assert first_message.content == preceding_text
    assert first_message.tool_calls == []

    second_delta = (
        '"name": "get_weather", "parameters": {"city": "Tokyo"}}<|action_end|>'
    )
    _, second_message = _apply_delta(parser, current_text, second_delta)

    assert second_message is not None
    assert second_message.content is None
    assert len(second_message.tool_calls) == 1
    call = second_message.tool_calls[0]
    assert call.id is not None
    assert call.index == 0
    assert call.type == "function"
    assert call.function is not None
    assert call.function.name == "get_weather"
    assert call.function.arguments is not None
    assert json.loads(call.function.arguments) == {"city": "Tokyo"}
