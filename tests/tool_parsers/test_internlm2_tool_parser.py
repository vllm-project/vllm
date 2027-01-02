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
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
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


def test_extract_tool_calls_rejects_unregistered_tool(
    default_tokenizer: TokenizerLike,
) -> None:
    """Unregistered tool names must be rejected when tools are provided."""
    registered_tool = ChatCompletionToolsParam(
        type="function",
        function={
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {}},
        },
    )

    valid_output = (
        '<|action_start|><|plugin|>{"name": "get_weather", '
        '"parameters": {"city": "Tokyo"}}<|action_end|>'
    )
    unknown_output = (
        "Checking... "
        '<|action_start|><|plugin|>{"name": "delete_database", '
        '"parameters": {"force": true}}<|action_end|>'
    )

    # Tools passed to parser constructor
    parser_with_tools = Internlm2ToolParser(default_tokenizer, tools=[registered_tool])
    valid_res = parser_with_tools.extract_tool_calls(valid_output, request=None)
    assert valid_res.tools_called is True
    assert len(valid_res.tool_calls) == 1
    assert valid_res.tool_calls[0].function.name == "get_weather"

    rejected_res = parser_with_tools.extract_tool_calls(unknown_output, request=None)
    assert rejected_res.tools_called is False
    assert rejected_res.tool_calls == []
    assert rejected_res.content == "Checking... "

    # Tools passed via request.tools
    parser_without_tools = Internlm2ToolParser(default_tokenizer)
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        tools=[registered_tool],
    )
    rejected_req_res = parser_without_tools.extract_tool_calls(
        unknown_output, request=request
    )
    assert rejected_req_res.tools_called is False
    assert rejected_req_res.tool_calls == []
    assert rejected_req_res.content == "Checking... "

    # No tools provided: preserves backward-compatible extraction
    unfiltered_res = parser_without_tools.extract_tool_calls(valid_output, request=None)
    assert unfiltered_res.tools_called is True
    assert len(unfiltered_res.tool_calls) == 1
    assert unfiltered_res.tool_calls[0].function.name == "get_weather"


def test_extract_tool_calls_skips_non_function_request_tools(
    default_tokenizer: TokenizerLike,
) -> None:
    """Custom-only Responses tools have no .function; filter them out."""
    request = ResponsesRequest(
        input="hi", tools=[{"type": "custom", "name": "emit_command"}]
    )
    parser = Internlm2ToolParser(default_tokenizer)
    output = (
        '<|action_start|><|plugin|>{"name": "emit_command", '
        '"parameters": {"command": "ls"}}<|action_end|>'
    )

    result = parser.extract_tool_calls(output, request=request)

    assert result.tools_called is True
    assert result.tool_calls[0].function.name == "emit_command"


def test_extract_tool_calls_checks_responses_function_tool_names(
    default_tokenizer: TokenizerLike,
) -> None:
    """Flat Responses FunctionTool has no .function; the name check must use .name."""
    request = ResponsesRequest(
        input="hi",
        tools=[
            {
                "type": "function",
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
    )
    parser = Internlm2ToolParser(default_tokenizer)

    valid = (
        '<|action_start|><|plugin|>{"name": "get_weather", '
        '"parameters": {"city": "Tokyo"}}<|action_end|>'
    )
    result = parser.extract_tool_calls(valid, request=request)
    assert result.tools_called is True

    unknown = (
        '<|action_start|><|plugin|>{"name": "delete_database", '
        '"parameters": {}}<|action_end|>'
    )
    rejected = parser.extract_tool_calls(unknown, request=request)
    assert rejected.tools_called is False
    assert rejected.tool_calls == []


def test_extract_tool_calls_without_request_tools(
    default_tokenizer: TokenizerLike,
) -> None:
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}])
    parser = Internlm2ToolParser(default_tokenizer)

    result = parser.extract_tool_calls("Hello", request=request)

    assert not result.tools_called
    assert result.content == "Hello"
