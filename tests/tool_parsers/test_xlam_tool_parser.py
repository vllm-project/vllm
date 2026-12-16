# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Generator

import pytest

from tests.tool_parsers.utils import StreamingToolReconstructor, get_function_delta
from vllm.entrypoints.generate.base.protocol import (
    DeltaMessage,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser import ParserManager
from vllm.tokenizers import TokenizerLike, get_tokenizer
from vllm.tokenizers.detokenizer_utils import detokenize_incrementally
from vllm.tool_parsers.xlam_tool_parser import xLAMToolParser

# Use a common model that is likely to be available
MODEL = "Salesforce/Llama-xLAM-2-8B-fc-r"
TIME_CALL = '{"name":"time","arguments":{}}'
LEGACY_CALL = f"[TOOL_CALLS][{TIME_CALL}]"
TAGGED_CALL = '<tool_call>{"name":"weather","arguments":{}}</tool_call>'


@pytest.fixture(scope="module")
def xlam_tokenizer():
    return get_tokenizer(tokenizer_name=MODEL)


@pytest.fixture
def xlam_tool_parser(xlam_tokenizer):
    return xLAMToolParser(xlam_tokenizer)


def assert_tool_calls(
    actual_tool_calls: list[ToolCall], expected_tool_calls: list[ToolCall]
):
    assert len(actual_tool_calls) == len(expected_tool_calls)

    for actual_tool_call, expected_tool_call in zip(
        actual_tool_calls, expected_tool_calls
    ):
        assert isinstance(actual_tool_call.id, str)
        assert len(actual_tool_call.id) > 16

        assert actual_tool_call.type == "function"
        assert actual_tool_call.function == expected_tool_call.function


def stream_delta_message_generator(
    xlam_tool_parser: xLAMToolParser,
    xlam_tokenizer: TokenizerLike,
    model_output: str,
    request: ChatCompletionRequest | None = None,
) -> Generator[DeltaMessage, None, None]:
    all_token_ids = xlam_tokenizer.encode(model_output, add_special_tokens=False)

    previous_text = ""
    previous_tokens = None
    prefix_offset = 0
    read_offset = 0
    for i, delta_token in enumerate(all_token_ids):
        delta_token_ids = [delta_token]
        previous_token_ids = all_token_ids[:i]
        current_token_ids = all_token_ids[: i + 1]

        (new_tokens, delta_text, new_prefix_offset, new_read_offset) = (
            detokenize_incrementally(
                tokenizer=xlam_tokenizer,
                all_input_ids=current_token_ids,
                prev_tokens=previous_tokens,
                prefix_offset=prefix_offset,
                read_offset=read_offset,
                skip_special_tokens=False,
                spaces_between_special_tokens=True,
            )
        )

        current_text = previous_text + delta_text

        delta_message = xlam_tool_parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request=request,
        )
        if delta_message:
            yield delta_message

        previous_text = current_text
        previous_tokens = (
            previous_tokens + new_tokens if previous_tokens else new_tokens
        )
        prefix_offset = new_prefix_offset
        read_offset = new_read_offset


@pytest.mark.parametrize(
    "model_output",
    [
        "This is a test",
        '```json\n{"name":"weather","arguments":{}}\n```',
        f"<think>{TAGGED_CALL}</think>Done.",
        f"Maybe {TAGGED_CALL}</think>Done.",
        f"<think>Maybe {TAGGED_CALL}",
        f"<think>First</think><think>{TAGGED_CALL}</think>Done.",
        f"Example:\n```xml\n{TAGGED_CALL}\n```",
        f"Example:\n\n    {TAGGED_CALL}",
        f"## Example\r\n    {TAGGED_CALL}",
        f"    <think>Plan</think>{TAGGED_CALL}",
        f"\n\t<think>Plan</think>{TAGGED_CALL}",
        f"- ~~~xml\n  {TAGGED_CALL}\n  ~~~",
        f"Use \\``{TAGGED_CALL}` here.",
        f"`{LEGACY_CALL}`",
        f"<think>{LEGACY_CALL}</think>Done.",
        f"\t{TAGGED_CALL}",
        f"````markdown\n```xml\n{TAGGED_CALL}\n```\n````",
        f"```xml\nLiteral ``` ticks\n{TAGGED_CALL}\n```",
        f"Use `{TAGGED_CALL}` as an example.",
        f"# The ` character\nUse `{TAGGED_CALL}` here.",
        'Before<tool_call>{"name":"weather"}</tool_call>After',
        'Before<tool_call>{"name":"weather","arguments":null}</tool_call>After',
        '<tool_call>{"name":"weather","arguments":"invalid"}</tool_call>',
        "  `<tool_call>[]</tool_call>` <tool_call>[null]</tool_call>  ",
        f"<think>{TAGGED_CALL}</think>" + '{"name":"weather","arguments":{}}',
    ],
)
def test_extract_tool_calls_no_tools(xlam_tool_parser, model_output):
    extracted_tool_calls = xlam_tool_parser.extract_tool_calls(
        model_output, request=None
    )
    assert not extracted_tool_calls.tools_called
    assert extracted_tool_calls.tool_calls == []
    assert extracted_tool_calls.content == model_output


@pytest.mark.parametrize(
    ("output", "content"),
    [
        ("[]", None),
        ("Done.\n```json\n[]\n```", "Done."),
        ("<tool_call>[]</tool_call>", ""),
        ("Done.<tool_call> [ ] </tool_call> Bye.", "Done. Bye."),
    ],
)
def test_empty_call_array(xlam_tool_parser, output, content):
    result = xlam_tool_parser.extract_tool_calls(output, request=None)
    assert not result.tools_called
    assert result.tool_calls == []
    assert result.content == content


@pytest.mark.parametrize("suffix", [",", " for time."])
def test_legacy_array_with_trailing_text(xlam_tool_parser, suffix):
    prefix = f"Use {LEGACY_CALL}{suffix}"
    result = xlam_tool_parser.extract_tool_calls(f"{prefix}\n{TAGGED_CALL}", None)
    assert result.content == prefix
    (call,) = result.tool_calls
    assert call.function.name == "weather"


@pytest.mark.parametrize("prefix", [f"{LEGACY_CALL}\n", "<think>Plan</think>"])
def test_json_fence_priority(xlam_tool_parser, prefix):
    output = prefix + '```json\n[{"name":"weather","arguments":{}}]\n```'
    result = xlam_tool_parser.extract_tool_calls(output, request=None)
    assert result.content == prefix.rstrip()
    (call,) = result.tool_calls
    assert call.function.name == "weather"


def test_backticks_in_call_arguments(xlam_tool_parser):
    tag = '<tool_call>{"name":"lookup","arguments":{"key":"`"}}</tool_call>'
    prefix = "<think>What does ` mean?</think>"
    example = f" Example: `{TAGGED_CALL}`."
    result = xlam_tool_parser.extract_tool_calls(prefix + tag * 2 + example, None)
    assert result.content == prefix + example
    assert [call.function.name for call in result.tool_calls] == ["lookup", "lookup"]
    for call in result.tool_calls:
        assert json.loads(call.function.arguments) == {"key": "`"}


def test_empty_tagged_array_with_legacy_calls(xlam_tool_parser):
    prefix = "Done.<tool_call>[]</tool_call>"
    output = prefix + LEGACY_CALL
    result = xlam_tool_parser.extract_tool_calls(output, request=None)
    assert result.content == prefix
    (call,) = result.tool_calls
    assert call.function.name == "time"


@pytest.mark.parametrize(
    "output",
    [
        LEGACY_CALL + TAGGED_CALL,
        f"{LEGACY_CALL}\n{TAGGED_CALL}",
        f'{TAGGED_CALL}\n[TOOL_CALLS][{TIME_CALL},{{"name":"bad","arguments":null}}]',
        TAGGED_CALL + '\n```json\n[{"name":"time","arguments":{}}]\n```',
    ],
)
def test_legacy_calls_take_precedence_over_tagged_call(xlam_tool_parser, output):
    result = xlam_tool_parser.extract_tool_calls(output, request=None)
    assert result.content == TAGGED_CALL
    (call,) = result.tool_calls
    assert call.function.name == "time"


@pytest.mark.parametrize(
    ("prefix", "legacy"),
    [
        ("[TOOL_CALLS][]\n" + TAGGED_CALL, "[TOOL_CALLS]{}"),
        (f"```xml\n{TAGGED_CALL}\n```", "```json\n{}\n```"),
        (f"    {TAGGED_CALL}", "[TOOL_CALLS]{}"),
    ],
)
def test_legacy_array_preserves_examples(xlam_tool_parser, prefix, legacy):
    calls = '[{"name":"time","arguments":{}}]'
    output = prefix + "\n" + legacy.format(calls)
    result = xlam_tool_parser.extract_tool_calls(output, request=None)
    assert result.content == prefix
    (call,) = result.tool_calls
    assert call.function.name == "time"


@pytest.mark.parametrize("array", ["[]", "[null]", "[invalid]"])
def test_tagged_call_after_unusable_legacy_array(xlam_tool_parser, array):
    prefix = f"[TOOL_CALLS]{array}"
    output = f"{prefix}\n{TAGGED_CALL}"
    result = xlam_tool_parser.extract_tool_calls(output, request=None)
    assert result.content == prefix
    (call,) = result.tool_calls
    assert call.function.name == "weather"


@pytest.mark.parametrize(
    "prefix",
    [
        r"Use \` for inline code. ",
        "Use the ` character. ",
        f"~~~~xml\n{TAGGED_CALL}\n~~~~~\n",
        f"> - ~~~xml\n>   {TAGGED_CALL}\n>   ~~~\n\n",
        f"    {TAGGED_CALL}\n",
        f"\n\n    {TAGGED_CALL}\n\n",
        f"Example:\n\n    output:\n\t{TAGGED_CALL}\n",
        "Checking.\n    ",
        "Checking.\n\n   ",
    ],
)
def test_tagged_array_after_markdown(xlam_tool_parser, prefix):
    tagged = '<tool_call>[{"name":"time","arguments":{}}]</tool_call>'
    result = xlam_tool_parser.extract_tool_calls(prefix + tagged, request=None)
    assert result.content == prefix.rstrip()
    (call,) = result.tool_calls
    assert call.function.name == "time"
    assert json.loads(call.function.arguments) == {}


@pytest.mark.parametrize(
    "prefix",
    [
        f"<think>\n{LEGACY_CALL}\n</think>",
        f"<think>\n```json\n[{TIME_CALL}]\n```\n</think>",
        f"[TOOL_CALLS][]\n~~~text\n{LEGACY_CALL}\n~~~\n",
        f"\n    {LEGACY_CALL}\n\n",
        f"`{LEGACY_CALL}` ",
    ],
)
@pytest.mark.parametrize("array", [False, True])
def test_literal_legacy_marker_before_tag(xlam_tool_parser, prefix, array):
    payload = '{"name":"weather","arguments":{}}'
    tag = f"<tool_call>[{payload}]</tool_call>" if array else TAGGED_CALL
    result = xlam_tool_parser.extract_tool_calls(prefix + tag, request=None)
    assert result.content == prefix.rstrip()
    (call,) = result.tool_calls
    assert call.function.name == "weather"


def test_legacy_call_preserves_visible_text_after_think(xlam_tool_parser):
    prefix = f"<think>Plan</think>Checking.\n{TAGGED_CALL}"
    result = xlam_tool_parser.extract_tool_calls(f"{prefix}\n{LEGACY_CALL}", None)
    assert result.content == prefix
    (call,) = result.tool_calls
    assert call.function.name == "time"


@pytest.mark.parametrize("separator", [" ", "\n", "\r", "\r\n"])
def test_link_title_before_code_span(xlam_tool_parser, separator):
    prefix = f'See [guide](help{separator}"The ` character"). Use `{TAGGED_CALL}` here.'
    result = xlam_tool_parser.extract_tool_calls(prefix + TAGGED_CALL, None)
    assert result.content == prefix
    (call,) = result.tool_calls
    assert call.function.name == "weather"


def test_indented_json_inside_tag(xlam_tool_parser):
    output = '<tool_call>\n\n    {"name":"weather","arguments":{}}\n</tool_call>'
    result = xlam_tool_parser.extract_tool_calls(output, request=None)
    assert result.content == ""
    (call,) = result.tool_calls
    assert call.function.name == "weather"
    assert json.loads(call.function.arguments) == {}


def test_array_after_reasoning_example(xlam_tool_parser):
    prefix = f"<think>{TAGGED_CALL}</think>"
    output = prefix + '[{"name":"time","arguments":{"text":"<tool_call>"}}]'
    result = xlam_tool_parser.extract_tool_calls(output, request=None)
    assert result.content == prefix
    (call,) = result.tool_calls
    assert call.function.name == "time"


def test_tagged_calls_preserve_surrounding_text(xlam_tool_parser):
    prefix = f"<think>{TAGGED_CALL}</think>Checking."
    second = '<tool_call>[{"name":"time","arguments":{"text":"</think>"}}]</tool_call>'
    malformed = "<tool_call>invalid</tool_call>"
    output = f"{prefix}{TAGGED_CALL}{second}Done.{malformed}"
    result = xlam_tool_parser.extract_tool_calls(output, request=None)
    assert result.content == f"{prefix}Done.{malformed}"
    first, last = result.tool_calls
    assert first.function.name == "weather"
    assert last.function.name == "time"
    assert json.loads(last.function.arguments) == {"text": "</think>"}


def test_tagged_array_with_literal_closing_tag(xlam_tool_parser):
    obj = {"name": "weather", "arguments": {"text": "</tool_call>"}}
    output = f"<tool_call>{json.dumps([obj, None])}</tool_call>"
    result = xlam_tool_parser.extract_tool_calls(output, request=None)
    (call,) = result.tool_calls
    assert json.loads(call.function.arguments) == obj["arguments"]


@pytest.mark.parametrize("arguments", [{}, {"city": "Paris"}])
def test_tagged_call_stream_final_arguments(xlam_tokenizer, arguments):
    request = ChatCompletionRequest(
        messages=[],
        tools=[{"type": "function", "function": {"name": "weather"}}],
        stream=True,
        tool_choice="auto",
    )
    parser_cls = ParserManager.get_parser(
        tool_parser_name="xlam", enable_auto_tools=True
    )
    assert parser_cls is not None
    parser = parser_cls(xlam_tokenizer, request.tools)
    output = TAGGED_CALL.replace("{}", json.dumps(arguments, separators=(",", ":")))
    tokens = xlam_tokenizer.encode(output, add_special_tokens=False)
    result = StreamingToolReconstructor()
    for start in range(0, len(tokens), 8):
        chunk = tokens[start : start + 8]
        delta = parser.parse_delta(
            xlam_tokenizer.decode(chunk),
            chunk,
            request,
            prompt_token_ids=[],
            finished=start + 8 >= len(tokens),
        )
        if delta:
            result.append_delta(delta)
    (call,) = result.tool_calls
    assert call.function.name == "weather"
    assert json.loads(call.function.arguments) == arguments


@pytest.mark.parametrize(
    ids=[
        "single_object_with_tool_call_xml_tags",
        "parallel_tool_calls",
        "single_tool_with_think_tag",
        "single_tool_with_json_code_block",
        "single_tool_with_tool_calls_tag",
        "single_tool_with_tool_call_xml_tags",
    ],
    argnames=["model_output", "expected_tool_calls", "expected_content"],
    argvalues=[
        (
            (
                'Checking.<tool_call>{"name":"weather","arguments":{"city":"Dallas"}}'
                "</tool_call>"
            ),
            [
                ToolCall(
                    function=FunctionCall(
                        name="weather", arguments='{"city": "Dallas"}'
                    )
                )
            ],
            "Checking.",
        ),
        (
            """[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}, {"name": "get_current_weather", "arguments": {"city": "Orlando", "state": "FL", "unit": "fahrenheit"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                ),
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Orlando",
                                "state": "FL",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                ),
            ],
            None,
        ),
        (
            """<think>I'll help you with that.</think>[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "<think>I'll help you with that.</think>",
        ),
        (
            """I'll help you with that.\n```json\n[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]\n```""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "I'll help you with that.",
        ),
        (
            """I'll check the weather for you.[TOOL_CALLS][{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "I'll check the weather for you.",
        ),
        (
            """I'll help you check the weather.<tool_call>[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]</tool_call>""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "I'll help you check the weather.",
        ),
    ],
)
def test_extract_tool_calls(
    xlam_tool_parser, model_output, expected_tool_calls, expected_content
):
    extracted_tool_calls = xlam_tool_parser.extract_tool_calls(
        model_output, request=None
    )
    assert extracted_tool_calls.tools_called

    assert_tool_calls(extracted_tool_calls.tool_calls, expected_tool_calls)

    assert extracted_tool_calls.content == expected_content


@pytest.mark.parametrize(
    ids=["list_structured_tool_call"],
    argnames=["model_output", "expected_tool_calls", "expected_content"],
    argvalues=[
        (
            """[{"name": "get_current_weather", "arguments": {"city": "Seattle", "state": "WA", "unit": "celsius"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Seattle",
                                "state": "WA",
                                "unit": "celsius",
                            }
                        ),
                    )
                )
            ],
            None,
        ),
    ],
)
def test_extract_tool_calls_list_structure(
    xlam_tool_parser, model_output, expected_tool_calls, expected_content
):
    """Test extraction of tool calls when the model outputs a list-structured tool call."""  # noqa: E501
    extracted_tool_calls = xlam_tool_parser.extract_tool_calls(
        model_output, request=None
    )
    assert extracted_tool_calls.tools_called

    assert_tool_calls(extracted_tool_calls.tool_calls, expected_tool_calls)

    assert extracted_tool_calls.content == expected_content


# Test for preprocess_model_output method
def test_preprocess_model_output(xlam_tool_parser):
    # Test with list structure
    model_output = (
        """[{"name": "get_current_weather", "arguments": {"city": "Seattle"}}]"""  # noqa: E501
    )
    content, potential_tool_calls = xlam_tool_parser.preprocess_model_output(
        model_output
    )
    assert content is None
    assert potential_tool_calls == model_output

    # Test with thinking tag
    model_output = """<think>I'll help you with that.</think>[{"name": "get_current_weather", "arguments": {"city": "Seattle"}}]"""  # noqa: E501
    content, potential_tool_calls = xlam_tool_parser.preprocess_model_output(
        model_output
    )
    assert content == "<think>I'll help you with that.</think>"
    assert (
        potential_tool_calls
        == '[{"name": "get_current_weather", "arguments": {"city": "Seattle"}}]'
    )

    # Test with JSON code block
    model_output = """I'll help you with that.
```json
[{"name": "get_current_weather", "arguments": {"city": "Seattle"}}]
```"""
    content, potential_tool_calls = xlam_tool_parser.preprocess_model_output(
        model_output
    )
    assert content == "I'll help you with that."
    assert "get_current_weather" in potential_tool_calls

    # Test with no tool calls
    model_output = """I'll help you with that."""
    content, potential_tool_calls = xlam_tool_parser.preprocess_model_output(
        model_output
    )
    assert content == model_output
    assert potential_tool_calls is None


# Simulate streaming to test extract_tool_calls_streaming
def test_streaming_with_list_structure(xlam_tool_parser):
    # Reset streaming state
    xlam_tool_parser.prev_tool_calls = []
    xlam_tool_parser.current_tools_sent = []
    xlam_tool_parser.streamed_args = []
    xlam_tool_parser.current_tool_id = -1

    # Simulate receiving a message with list structure
    current_text = (
        """[{"name": "get_current_weather", "arguments": {"city": "Seattle"}}]"""  # noqa: E501
    )

    # First call to set up the tool
    xlam_tool_parser.extract_tool_calls_streaming(
        previous_text="",
        current_text=current_text,
        delta_text="]",
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
        request=None,
    )

    # Make sure the tool is set up correctly
    assert xlam_tool_parser.current_tool_id >= 0, "Tool index should be initialized"

    # Manually set up the state for sending the tool name
    xlam_tool_parser.current_tools_sent = [False]

    # Call to send the function name
    result = xlam_tool_parser.extract_tool_calls_streaming(
        previous_text=current_text,
        current_text=current_text,
        delta_text="",
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
        request=None,
    )

    # Check that we get a result with the proper tool call
    if result is not None:
        assert hasattr(result, "tool_calls")
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "get_current_weather"


@pytest.mark.parametrize(
    ids=[
        "parallel_tool_calls",
        "single_tool_with_think_tag",
        "single_tool_with_json_code_block",
        "single_tool_with_tool_calls_tag",
        "single_tool_with_tool_call_xml_tags",
    ],
    argnames=["model_output", "expected_tool_calls", "expected_content"],
    argvalues=[
        (
            """[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}, {"name": "get_current_weather", "arguments": {"city": "Orlando", "state": "FL", "unit": "fahrenheit"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                ),
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Orlando",
                                "state": "FL",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                ),
            ],
            "",
        ),
        (
            """<think>I'll help you with that.</think>[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "<think>I'll help you with that.</think>",
        ),
        (
            """```json\n[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]\n```""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "",
        ),
        (
            """[TOOL_CALLS][{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "",
        ),
        (
            """I can help with that.<tool_call>[{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}]</tool_call>""",  # noqa: E501
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {
                                "city": "Dallas",
                                "state": "TX",
                                "unit": "fahrenheit",
                            }
                        ),
                    )
                )
            ],
            "I can help with that.",
        ),
    ],
)
def test_extract_tool_calls_streaming_incremental(
    xlam_tool_parser,
    xlam_tokenizer,
    model_output,
    expected_tool_calls,
    expected_content,
):
    """Verify the XLAM Parser streaming behavior by verifying each chunk is as expected."""  # noqa: E501
    request = ChatCompletionRequest(model=MODEL, messages=[])

    chunks = []
    for delta_message in stream_delta_message_generator(
        xlam_tool_parser, xlam_tokenizer, model_output, request
    ):
        chunks.append(delta_message)

    # Should have multiple chunks
    assert len(chunks) >= 3

    # Should have a chunk with tool header (id, name, type) for the first tool call
    header_found = False
    expected_first_tool = expected_tool_calls[0]
    for chunk in chunks:
        if chunk.tool_calls and chunk.tool_calls[0].id:
            header_found = True
            assert chunk.tool_calls[0].function is not None
            assert (
                chunk.tool_calls[0].function.name == expected_first_tool.function.name
            )
            assert chunk.tool_calls[0].type == "function"
            # Arguments may be empty initially or None
            if chunk.tool_calls[0].function.arguments is not None:
                # If present, should be empty string initially
                assert chunk.tool_calls[0].function.arguments == ""
            break
    assert header_found

    # Should have chunks with incremental arguments
    arg_chunks = []
    for chunk in chunks:
        if not chunk.tool_calls:
            continue
        assert chunk.tool_calls[0].function is not None
        if (
            chunk.tool_calls[0].function.arguments
            and chunk.tool_calls[0].function.arguments != ""
            and chunk.tool_calls[0].index
            == 0  # Only collect arguments from the first tool call
        ):
            arg_chunks.append(chunk.tool_calls[0].function.arguments)

    # Arguments should be streamed incrementally
    assert len(arg_chunks) > 1

    # Concatenated arguments should form valid JSON for the first tool call
    full_args = "".join(arg_chunks)
    parsed_args = json.loads(full_args)
    expected_args = json.loads(expected_first_tool.function.arguments)
    assert parsed_args == expected_args


@pytest.mark.parametrize("streaming", [False, True])
def test_extract_tool_calls_non_ascii(xlam_tool_parser, xlam_tokenizer, streaming):
    # Use parallel tool calls so the streaming path re-serializes arguments
    # (the ensure_ascii fix only runs when tool_count > 1).
    model_output = """[{"name": "get_current_weather", "arguments": {"city": "北京"}}, {"name": "get_current_weather", "arguments": {"city": "上海"}}]"""  # noqa: E501

    if streaming:
        request = ChatCompletionRequest(model=MODEL, messages=[])
        arg_chunks: list[str] = []
        for delta in stream_delta_message_generator(
            xlam_tool_parser, xlam_tokenizer, model_output, request
        ):
            if not delta.tool_calls:
                continue
            arguments = get_function_delta(delta.tool_calls[0]).arguments
            if arguments:
                arg_chunks.append(arguments)
        args = "".join(arg_chunks)
    else:
        extracted = xlam_tool_parser.extract_tool_calls(model_output, request=None)
        args = "".join(tc.function.arguments for tc in extracted.tool_calls)

    assert "北京" in args
    assert "\\u" not in args
