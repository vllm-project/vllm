# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from tests.tool_parsers.common_tests import (
    ToolParserTestConfig,
    ToolParserTests,
)
from tests.tool_parsers.utils import StreamingToolReconstructor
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
            allow_empty_or_json_empty_args=False,
            parallel_tool_calls_names=["get_weather", "get_time"],
        )

    @pytest.mark.parametrize(
        "chunks",
        [
            ["Use <fun", "ctions>\n<function_", "call> "],
            ["Use", " <functions>\n<function_call> "],
            ["Use <functions>\n<function_call> "],
        ],
    )
    def test_final_chunk_with_tool(self, tokenizer, chunks):
        result = _stream(
            tokenizer,
            *chunks[:-1],
            chunks[-1] + '{"name": "get_weather", "arguments": {"city": "Tokyo"}}',
        )
        assert result.other_content == "Use <functions>\n"
        (call,) = result.tool_calls
        assert call.function.name == "get_weather"
        assert call.function.arguments == '{"city": "Tokyo"}'

    def test_wait_for_valid_wrapper(self, tokenizer):
        chunks = (
            '<function_call> {"name": "get_weather", "arguments": {"city": "To',
            "ky",
            'o"}',
        )
        for n in (2, 3):
            pending = _stream(tokenizer, *chunks[:n], finished=False)
            assert not pending.tool_calls
            assert pending.other_content == ""

        result = _stream(tokenizer, *chunks, "}", finished=False)
        (call,) = result.tool_calls
        assert call.function.name == "get_weather"
        assert call.function.arguments == '{"city": "Tokyo"}'

        invalid = _stream(tokenizer, *chunks, " ,}", finished=False)
        assert not invalid.tool_calls
        assert invalid.other_content == "".join(chunks) + " ,}"

    @pytest.mark.parametrize(
        "followup", ["", '<function_call> {"arguments":{},"name":"refresh"}']
    )
    def test_malformed_wrapper_is_prose(self, tokenizer, test_config, followup):
        prefix = test_config.single_tool_call_output[:-1]
        bad = prefix + ",}\n"
        text = bad + followup
        expected = ["refresh"] if followup else []
        request = ChatCompletionRequest(messages=[], tools=TOOLS)
        _, content, calls = _parser(tokenizer, request).parse(
            text, request, enable_auto_tools=True
        )
        assert content == bad
        assert [c.name for c in calls or []] == expected
        for chunks in ([text], [prefix, ",}\n", followup], list(text)):
            result = _stream(tokenizer, *chunks)
            assert result.other_content == bad
            assert [c.function.name for c in result.tool_calls] == expected

    def test_repeated_arguments_match_batch(self, tokenizer):
        prefix = '<function_call> {"name":"get_weather","arguments":{"city":"Paris"}'
        suffix = ',"arguments":{"city":"Tokyo"}}'
        text = prefix + suffix
        request = ChatCompletionRequest(messages=[], tools=TOOLS)
        _, content, calls = _parser(tokenizer, request).parse(
            text, request, enable_auto_tools=True
        )
        assert not content
        (expected,) = calls
        assert expected.name == "get_weather"
        assert json.loads(expected.arguments) == {"city": "Tokyo"}
        for chunks in ([text], [prefix, suffix], list(text)):
            result = _stream(tokenizer, *chunks)
            assert not result.other_content
            (call,) = result.tool_calls
            assert call.function.name == expected.name
            assert call.function.arguments == expected.arguments

    def test_trailing_newline(self, tokenizer, test_config):
        text = test_config.single_tool_call_output
        for chunks in ([text + "\n"], [text, "\n"], list(text + "\n")):
            result = _stream(tokenizer, *chunks)
            assert result.other_content == ""
            (call,) = result.tool_calls
            assert call.function.name == "get_weather"

    @pytest.mark.parametrize(
        ("literal", "separator"),
        [
            ("{bad} as an example. ", "\n"),
            ("{} as an example. ", "\n"),
            ('{"name":"f","arguments":"{}"} as an example. ', "\n"),
            ("{}    ", "    "),
            ("{bad}\t", "\t"),
        ],
    )
    def test_literal_before_parallel_calls(self, tokenizer, literal, separator):
        text = f"Use <function_call> {literal}"
        call = '<function_call> {"name":"refresh","arguments":{}}'
        request = ChatCompletionRequest(messages=[], tools=TOOLS)
        _, content, calls = _parser(tokenizer, request).parse(
            text + call + separator + call, request, enable_auto_tools=True
        )
        assert content == text
        assert [c.name for c in calls] == ["refresh", "refresh"]
        result = _stream(tokenizer, text, call + separator, call)
        assert result.other_content == text
        assert [t.function.name for t in result.tool_calls] == ["refresh", "refresh"]

    @pytest.mark.parametrize(
        ("chunks", "expected"),
        [
            (["1", "2", "e-3}}"], 0.012),
            (["1.2", "3", "e2}}"], 123.0),
            (['"y"}}', ""], "y"),
        ],
    )
    def test_streamed_argument_value(self, tokenizer, chunks, expected):
        prefix = '<function_call> {"name":"test_function","arguments":{"x":'
        result = _stream(tokenizer, prefix + chunks[0], *chunks[1:])
        (call,) = result.tool_calls
        assert call.function.name == "test_function"
        assert json.loads(call.function.arguments) == {"x": expected}

    @pytest.mark.parametrize(
        "prefix",
        [
            "Use ```foo```. ",
            "```foo``` is an inline example. ",
            "About ~~~ miles. ",
            "Checking `C:\\`.\n",
            "Escaped \\`.\n",
            "The backtick character is `.\n",
            "To begin, type <function_call> { followed by the name.\n",
            'Use `this\n<function_call> {"name":"refresh","arguments":{}}\nexample`.\n',
            'Use \\``<function_call> {"name":"refresh","arguments":{}}` here.\n',
            'See [x](url "A `"). `<function_call> {"name":"refresh","arguments":{}}`.',
            '![`<function_call> {"name":"refresh","arguments":{}}`](example.png)\n',
            'See\n  ~~~json\n<function_call> {"name":"refresh","arguments":{}}\n~~~\n',
            'Example\n\n    <function_call> {"name":"refresh","arguments":{}}\n',
            '> ~~~json\n> <function_call> {"name":"refresh","arguments":{}}\n> ~~~\n',
            '- ~~~json\n  <function_call> {"name":"refresh","arguments":{}}\n  ~~~\n',
            'Type \\<function_call> {"name":"refresh","arguments":{}}\n',
        ],
    )
    def test_call_after_markdown(self, tokenizer, test_config, prefix):
        text = prefix + test_config.single_tool_call_output
        request = ChatCompletionRequest(messages=[], tools=TOOLS)
        _, content, calls = _parser(tokenizer, request).parse(
            text, request, enable_auto_tools=True
        )
        assert content == prefix
        assert [call.name for call in calls] == ["get_weather"]
        result = _stream(tokenizer, *text)
        assert result.other_content == prefix
        assert [call.function.name for call in result.tool_calls] == ["get_weather"]

    @pytest.mark.parametrize(
        "suffix", ["Next.", "<function_call> {}", "<function_call> {bad}"]
    )
    def test_newline_before_trailing_prose(self, tokenizer, test_config, suffix):
        request = ChatCompletionRequest(messages=[], tools=TOOLS)
        text = "Hi." + test_config.single_tool_call_output + "\n" + suffix
        _, content, calls = _parser(tokenizer, request).parse(
            text, request, enable_auto_tools=True
        )
        assert content == "Hi.\n" + suffix
        assert len(calls) == 1
        result = _stream(
            tokenizer, "Hi.", test_config.single_tool_call_output, "\n", *suffix
        )
        assert result.other_content == "Hi.\n" + suffix
        assert len(result.tool_calls) == 1

    def test_extract_without_request(self, tool_parser, test_config):
        result = tool_parser.extract_tool_calls(
            test_config.surrounding_text_output, request=None
        )
        assert result.content == "Let me check the weather for you.\n"
        (call,) = result.tool_calls
        assert call.function.name == "get_weather"

    @pytest.mark.parametrize("tools", [TOOLS, None])
    def test_disabled_tools_preserve_text(self, tokenizer, test_config, tools):
        text = f"Example: {test_config.single_tool_call_output} leave unchanged."
        request = ChatCompletionRequest(messages=[], tools=tools, tool_choice="none")
        parser = _parser(tokenizer, request)
        _, content, calls = parser.parse(text, request, enable_auto_tools=True)
        assert content == text
        assert not calls

    @pytest.mark.parametrize(
        ("text", "choice"),
        [
            ("Type <fun", "auto"),
            ("Use <function_call> as a marker.", "auto"),
            ("Use <function_call> {}", "auto"),
            ("Use <function_call> {bad}", "auto"),
            ('See `<function_call> {"name":"refresh","arguments":{}}`.', "auto"),
            ('```json\n<function_call> {"name":"refresh","arguments":{}}\n```', "auto"),
            ('Use <function_call> {"name": "refresh", "arguments": {', "auto"),
            ('<function_call> {"name":"refresh","arguments":{"x":1', "auto"),
            ('<function_call> {"name":"refresh","arguments":{"x":1}', "auto"),
            ('<function_call> {"name":"refresh","arguments":{"x":NaN}}', "auto"),
            ('<function_call> {"name":"refresh","arguments":{"x":1e400}}', "auto"),
            ('<function_call> {"name":"refresh","arguments":{},', "auto"),
            ('<function_call> {"name": "refresh", "arguments": {}}', "none"),
        ],
    )
    def test_literal_text(self, tokenizer, text, choice):
        request = ChatCompletionRequest(messages=[], tools=TOOLS, tool_choice=choice)
        _, content, calls = _parser(tokenizer, request).parse(
            text, request, enable_auto_tools=True
        )
        assert content == text
        assert not calls
        for chunks in ([text], list(text)):
            result = _stream(tokenizer, *chunks, choice=choice)
            assert result.other_content == text
            assert not result.tool_calls


def _parser(tokenizer, request):
    cls = ParserManager.get_parser(
        tool_parser_name="granite-20b-fc", enable_auto_tools=True
    )
    assert cls is not None
    return cls(tokenizer, request.tools)


def _stream(tokenizer, *chunks, choice="auto", finished=True):
    request = ChatCompletionRequest(
        messages=[], tools=TOOLS, stream=True, tool_choice=choice
    )
    parser = _parser(tokenizer, request)
    result = StreamingToolReconstructor()
    for i, chunk in enumerate(chunks):
        delta = parser.parse_delta(
            chunk,
            [],
            request,
            prompt_token_ids=[],
            finished=finished and i == len(chunks) - 1,
        )
        if delta:
            result.append_delta(delta)
    return result
