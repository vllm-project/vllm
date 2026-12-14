# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the engine-based Qwen3 tool call parser.

These validate that the engine-driven parser correctly handles
Qwen3 XML-style tool calls.
"""

import dataclasses
import json
from unittest.mock import MagicMock

import pytest

from tests.parser.engine.conftest import make_mock_tokenizer
from tests.parser.engine.streaming_helpers import (
    collect_content,
    collect_function_name,
    collect_tool_arguments,
    simulate_tool_streaming,
)
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.qwen3 import (
    TOOL_CALL_END,
    TOOL_CALL_START,
    qwen3_config,
)


@pytest.fixture
def mock_tokenizer():
    return make_mock_tokenizer(
        {
            TOOL_CALL_START: 100,
            TOOL_CALL_END: 101,
        }
    )


@pytest.fixture
def parser(mock_tokenizer):
    return ParserEngine(
        mock_tokenizer,
        parser_engine_config=qwen3_config(thinking=False),
    )


class TestNonStreaming:
    def test_no_tool_calls(self, parser, mock_request):
        result = parser.extract_tool_calls(
            "This is a regular response without any tool calls.",
            mock_request,
        )
        assert result.tools_called is False
        assert result.tool_calls == []
        assert result.content == ("This is a regular response without any tool calls.")

    def test_single_tool_call(self, parser, mock_request):
        text = (
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Tokyo</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "get_weather"
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args == {"city": "Tokyo"}

    def test_parallel_tool_calls(self, parser, mock_request):
        text = (
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Tokyo</parameter>\n"
            "</function>\n"
            "</tool_call>"
            "<tool_call>\n"
            "<function=get_time>\n"
            "<parameter=timezone>Asia/Tokyo</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0].function.name == "get_weather"
        assert result.tool_calls[1].function.name == "get_time"

        args0 = json.loads(result.tool_calls[0].function.arguments)
        assert args0 == {"city": "Tokyo"}
        args1 = json.loads(result.tool_calls[1].function.arguments)
        assert args1 == {"timezone": "Asia/Tokyo"}

    def test_various_data_types(self, parser, mock_request):
        text = (
            "<tool_call>\n<function=test_function>\n"
            "<parameter=string_field>hello</parameter>\n"
            "<parameter=int_field>42</parameter>\n"
            "<parameter=float_field>3.14</parameter>\n"
            "<parameter=bool_field>true</parameter>\n"
            "<parameter=null_field>null</parameter>\n"
            '<parameter=array_field>["a", "b", "c"]</parameter>\n'
            '<parameter=object_field>{"nested": "value"}</parameter>\n'
            "</function>\n</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["string_field"] == "hello"
        assert args["int_field"] == "42"
        assert args["float_field"] == "3.14"
        assert args["bool_field"] == "true"
        assert args["null_field"] == "null"
        assert args["array_field"] == '["a", "b", "c"]'
        assert args["object_field"] == '{"nested": "value"}'

    def test_empty_arguments(self, parser, mock_request):
        text = "<tool_call>\n<function=refresh>\n</function>\n</tool_call>"
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert result.tool_calls[0].function.name == "refresh"
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args == {}

    def test_surrounding_text(self, parser, mock_request):
        text = (
            "Let me check the weather for you.\n\n"
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=city>Tokyo</parameter>\n"
            "</function>\n</tool_call>\n\n"
            "I will get that information."
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert result.content is not None
        assert "Let me check the weather" in result.content
        assert result.tool_calls[0].function.name == "get_weather"

    def test_escaped_strings(self, parser, mock_request):
        text = (
            "<tool_call>\n<function=test_function>\n"
            '<parameter=quoted>He said "hello"</parameter>\n'
            "<parameter=path>C:\\Users\\file.txt</parameter>\n"
            "<parameter=newline>line1\nline2</parameter>\n"
            "</function>\n</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["quoted"] == 'He said "hello"'
        assert args["path"] == "C:\\Users\\file.txt"
        assert args["newline"] == "line1\nline2"

    def test_multiple_parameters(self, parser, mock_request):
        text = (
            "<tool_call>\n<function=search>\n"
            "<parameter=query>vllm parsing</parameter>\n"
            "<parameter=limit>10</parameter>\n"
            "<parameter=exact_match>false</parameter>\n"
            "</function>\n</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args == {
            "query": "vllm parsing",
            "limit": "10",
            "exact_match": "false",
        }

    def test_multiline_param_values(self, parser, mock_request):
        """Parameter values spanning multiple lines."""
        text = (
            "<tool_call>\n"
            "<function=Bash>\n"
            "<parameter=command>\n"
            "ls -la /tmp\n"
            "</parameter>\n"
            "<parameter=description>\n"
            "List files in /tmp directory\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "Bash"
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["command"] == "ls -la /tmp"
        assert args["description"] == "List files in /tmp directory"

    def test_multiline_two_tool_calls(self, parser, mock_request):
        """Two tool calls with multi-line parameter values (bug report)."""
        text = (
            "<tool_call>\n"
            "<function=Bash>\n"
            "<parameter=command>\n"
            "find /workspace -name '*.py' | head -20\n"
            "</parameter>\n"
            "<parameter=description>\n"
            "Find Python files\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
            "<tool_call>\n"
            "<function=Read>\n"
            "<parameter=file_path>\n"
            "/workspace/main.py\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0].function.name == "Bash"
        assert result.tool_calls[1].function.name == "Read"
        args0 = json.loads(result.tool_calls[0].function.arguments)
        assert "find /workspace" in args0["command"]
        assert "Find Python files" in args0["description"]
        args1 = json.loads(result.tool_calls[1].function.arguments)
        assert "/workspace/main.py" in args1["file_path"]

    def test_consecutive_tool_calls_without_tool_end(self, parser, mock_request):
        text = (
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Tokyo</parameter>\n"
            "</function>\n"
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Paris</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert len(result.tool_calls) == 2
        args0 = json.loads(result.tool_calls[0].function.arguments)
        assert args0 == {"city": "Tokyo"}
        args1 = json.loads(result.tool_calls[1].function.arguments)
        assert args1 == {"city": "Paris"}

    def test_nested_json_array_parameter(self, parser, mock_request):
        text = (
            "<tool_call>\n"
            "<function=AskUserQuestion>\n"
            "<parameter=questions>"
            '[{"question": "Pick a color",'
            ' "multiSelect": false, "answer": null}]'
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args == {
            "questions": '[{"question": "Pick a color",'
            ' "multiSelect": false, "answer": null}]',
        }

    @pytest.mark.parametrize(
        "unclosed_func",
        ["<function=function_name", "<function=function_name>"],
    )
    def test_regression_issue_58227(self, parser, mock_request, unclosed_func):
        """Regression issue 58227
        Check cases:
        * <function=...<tool_call>
        * <function=abc>...<function=
        """
        text = (
            f"Use <tool_call>\n{unclosed_func}\n"
            "Wait, let me call the real tool via <tool_call>:\n"
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Tokyo</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert result.tool_calls[-1].function.name == "get_weather"
        assert json.loads(result.tool_calls[-1].function.arguments) == {
            "city": "Tokyo",
        }

    def test_tool_call_tag_is_ok_inside_parameter(self, parser, mock_request):
        """Regression issue 58227
        Check that <tool_call> tag is ok inside parameter value
        """
        text = (
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=content>Document <tool_call> usage</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "write_file"
        assert json.loads(result.tool_calls[0].function.arguments) == {
            "content": "Document <tool_call> usage",
        }


class TestStreaming:
    def test_basic_streaming(self, parser, mock_request):
        chunks = [
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>Tokyo",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)

        name = collect_function_name(results)
        assert name == "get_weather"

        args_text = collect_tool_arguments(results)
        assert args_text
        parsed = json.loads(args_text)
        assert parsed == {"city": "Tokyo"}

    def test_streaming_multi_param(self, parser, mock_request):
        chunks = [
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>Tokyo</parameter>\n",
            "<parameter=unit>celsius</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)

        name = collect_function_name(results)
        assert name == "get_weather"

        args_text = collect_tool_arguments(results)
        assert args_text
        parsed = json.loads(args_text)
        assert parsed == {"city": "Tokyo", "unit": "celsius"}

    def test_streaming_args_arrive_incrementally(self, parser, mock_request):
        """Arguments must stream as intermediate deltas, not batch at
        tool-end."""
        chunks = [
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>Tokyo</parameter>\n",
            "<parameter=unit>celsius</parameter>\n",
            "<parameter=days>5</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)

        arg_deltas: list[str] = []
        for delta, _ in results:
            if delta and delta.tool_calls:
                for tc in delta.tool_calls:
                    if tc.function and tc.function.arguments:
                        arg_deltas.append(tc.function.arguments)

        assert len(arg_deltas) > 1, (
            f"Expected arguments across multiple deltas, got {len(arg_deltas)}: "
            f"{arg_deltas}"
        )
        concatenated = "".join(arg_deltas)
        parsed = json.loads(concatenated)
        assert parsed == {"city": "Tokyo", "unit": "celsius", "days": "5"}

    def test_streaming_long_string_arg_before_parameter_end(self, parser, mock_request):
        """Long string arguments should stream before the closing parameter tag."""
        chunks = [
            "<tool_call>\n",
            "<function=write_report>\n",
            "<parameter=content>",
            "Artificial intelligence has rapidly transformed the way ",
            "developers build dynamic applications with external tools.",
            "</param",
            "eter>\n",
            "</function>\n",
            "</tool_call>",
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)

        pre_close_arg_deltas: list[str] = []
        all_arg_deltas: list[str] = []
        for idx, (delta, _) in enumerate(results):
            if delta and delta.tool_calls:
                for tc in delta.tool_calls:
                    if tc.function and tc.function.arguments:
                        all_arg_deltas.append(tc.function.arguments)
                        if idx < 5:
                            pre_close_arg_deltas.append(tc.function.arguments)

        assert len(pre_close_arg_deltas) > 1, (
            "Expected long string arguments to stream incrementally before "
            f"</parameter>, got {pre_close_arg_deltas}"
        )
        partial_args = "".join(pre_close_arg_deltas)
        assert partial_args.startswith('{"content": "Artificial intelligence')
        assert partial_args.endswith("external tools.")
        assert not partial_args.endswith('"}')

        all_args = "".join(all_arg_deltas)
        assert json.loads(all_args) == {
            "content": (
                "Artificial intelligence has rapidly transformed the way "
                "developers build dynamic applications with external tools."
            )
        }

    def test_streaming_text_before_tool(self, parser, mock_request):
        chunks = [
            "Let me check ",
            "the weather. ",
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>Tokyo</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)
        assert collect_content(results).strip().startswith("Let me check")

    def test_streaming_empty_args(self, parser, mock_request):
        chunks = [
            "<tool_call>\n",
            "<function=refresh>\n",
            "</function>\n",
            "</tool_call>",
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)

        name = collect_function_name(results)
        assert name == "refresh"

    def test_streaming_split_parameter_tag(self, parser, mock_request):
        """Parameter tag split across chunks."""
        chunks = [
            "<tool_call>\n",
            "<function=test>\n",
            "<parameter=",
            "name>Alice",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)

        name = collect_function_name(results)
        assert name == "test"

        args_text = collect_tool_arguments(results)
        assert args_text
        parsed = json.loads(args_text)
        assert parsed["name"] == "Alice"

    def test_streaming_split_next_parameter_tag_is_buffered(self, parser, mock_request):
        """A split opening parameter tag must not leak into previous value."""
        chunks = [
            "<tool_call>\n",
            "<function=search>\n",
            "<parameter=query>hello ",
            "<param",
            "eter=limit>10</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)

        args_after_partial_tag = collect_tool_arguments(results[:4])
        assert "<param" not in args_after_partial_tag
        assert args_after_partial_tag == '{"query": "hello '

        args_text = collect_tool_arguments(results)
        assert json.loads(args_text) == {"query": "hello ", "limit": "10"}

    def test_streaming_numeric_values(self, parser, mock_request):
        chunks = [
            "<tool_call>\n",
            "<function=set_config>\n",
            "<parameter=count>42</parameter>\n",
            "<parameter=active>true</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)
        args_text = collect_tool_arguments(results)
        if args_text:
            parsed = json.loads(args_text)
            assert parsed["count"] == "42"
            assert parsed["active"] == "true"

    def test_streaming_parallel_calls(self, parser, mock_request):
        chunks = [
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>Tokyo</parameter>\n",
            "</function>\n",
            "</tool_call>",
            "<tool_call>\n",
            "<function=get_time>\n",
            "<parameter=tz>JST</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)

        names = []
        for delta, _ in results:
            if delta and delta.tool_calls:
                for tc in delta.tool_calls:
                    if tc.function and tc.function.name:
                        names.append(tc.function.name)

        assert "get_weather" in names
        assert "get_time" in names

    def test_streaming_value_split_across_chunks(self, parser, mock_request):
        """Parameter value split across multiple chunks."""
        chunks = [
            "<tool_call>\n",
            "<function=search>\n",
            "<parameter=query>hello ",
            "world",
            " test</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)

        args_text = collect_tool_arguments(results)
        assert args_text
        parsed = json.loads(args_text)
        assert parsed["query"] == "hello world test"

    def test_streaming_split_tool_call_tag(self, parser, mock_request):
        """<tool_call> arrives as a single special token; the rest of
        the content is split into fine-grained chunks."""
        chunks = [
            "<tool_call>\n",
            "<function=test>\n",
            "<parameter=x>1",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]
        results = simulate_tool_streaming(parser, mock_request, chunks)

        name = collect_function_name(results)
        assert name == "test"

        args_text = collect_tool_arguments(results)
        assert args_text
        parsed = json.loads(args_text)
        assert parsed["x"] == "1"

    def test_char_by_char_streaming(self, mock_request):
        """Feed text character-by-character to test lexer robustness.

        Uses a tokenizer without special token IDs because char-by-char
        delivery only occurs when the tokenizer splits the tag across
        multiple sub-word tokens (i.e., no dedicated special token).
        """
        tokenizer = MagicMock()
        tokenizer.encode.return_value = [1, 2, 3]
        tokenizer.get_vocab.return_value = {}
        tokenizer.decode.side_effect = lambda ids: "".join(
            chr(i) if i < 128 else f"<{i}>" for i in ids
        )
        no_tid_parser = ParserEngine(
            tokenizer, parser_engine_config=qwen3_config(thinking=False)
        )

        full_text = (
            "<tool_call>\n"
            "<function=echo>\n"
            "<parameter=msg>hi</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        chunks = list(full_text)
        results = simulate_tool_streaming(no_tid_parser, mock_request, chunks)

        name = collect_function_name(results)
        assert name == "echo"

        args_text = collect_tool_arguments(results)
        assert args_text
        parsed = json.loads(args_text)
        assert parsed == {"msg": "hi"}

    def test_streaming_multiline_param_values(self, parser, mock_request):
        """Multi-line parameter values in streaming mode."""
        chunks = [
            "<tool_call>\n",
            "<function=Bash>\n",
            "<parameter=command>\n",
            "ls -la /tmp\n",
            "</parameter>\n",
            "<parameter=description>\n",
            "List files\n",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]
        results = simulate_tool_streaming(parser, mock_request, chunks)

        name = collect_function_name(results)
        assert name == "Bash"

        args_text = collect_tool_arguments(results)
        assert args_text
        parsed = json.loads(args_text)
        assert "ls -la /tmp" in parsed["command"]
        assert "List files" in parsed["description"]

    def test_streaming_multiline_two_tool_calls(self, parser, mock_request):
        """Two tool calls with multi-line values — matches bug report."""
        chunks = [
            "<tool_call>\n",
            "<function=Bash>\n",
            "<parameter=command>\n",
            "find /workspace -name '*.py' | head -20\n",
            "</parameter>\n",
            "<parameter=description>\n",
            "Find Python files\n",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>",
            "<tool_call>\n",
            "<function=Read>\n",
            "<parameter=file_path>\n",
            "/workspace/main.py\n",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]
        results = simulate_tool_streaming(parser, mock_request, chunks)

        names = []
        for delta, _ in results:
            if delta and delta.tool_calls:
                for tc in delta.tool_calls:
                    if tc.function and tc.function.name:
                        names.append(tc.function.name)

        assert "Bash" in names
        assert "Read" in names

    @pytest.mark.parametrize(
        "unclosed_func",
        ["<function=function_name", "<function=function_name>"],
    )
    def test_streaming_regression_issue_58227(
        self, parser, mock_request, unclosed_func
    ):
        """Regression issue 58227
        Check cases:
        * <function=...<tool_call>
        * <function=abc>...<function=
        """
        chunks = [
            "Use <tool_call>\n",
            f"{unclosed_func}\n",
            "Wait, let me call the real tool via ",
            "<tool_call>",
            ":\n",
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>Tokyo</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]
        results = simulate_tool_streaming(parser, mock_request, chunks)

        calls_by_index: dict[int, dict[str, str]] = {}
        for delta, _ in results:
            if delta and delta.tool_calls:
                for tc in delta.tool_calls:
                    entry = calls_by_index.setdefault(
                        tc.index, {"name": "", "arguments": ""}
                    )
                    if tc.function:
                        if tc.function.name:
                            entry["name"] += tc.function.name
                        if tc.function.arguments:
                            entry["arguments"] += tc.function.arguments

        last_call = calls_by_index[max(calls_by_index)]
        assert last_call["name"] == "get_weather"
        assert json.loads(last_call["arguments"]) == {"city": "Tokyo"}

    def test_streaming_tool_call_tag_is_ok_inside_parameter(self, parser, mock_request):
        """Regression issue 58227
        Check that <tool_call> tag is ok inside parameter value
        """
        chunks = [
            "<tool_call>\n",
            "<function=write_file>\n",
            "<parameter=content>Document ",
            "<tool_call>",
            " usage</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]
        results = simulate_tool_streaming(parser, mock_request, chunks)

        assert collect_function_name(results) == "write_file"
        assert json.loads(collect_tool_arguments(results)) == {
            "content": "Document <tool_call> usage",
        }


class TestArgConverter:
    """Direct tests for the Qwen3 arg_converter with multi-line values."""

    def test_multiline_param_values(self):
        from vllm.parser.qwen3 import (
            _qwen3_arg_converter,
        )

        raw = (
            "<parameter=command>\n"
            "ls -la /tmp\n"
            "</parameter>\n"
            "<parameter=description>\n"
            "List files\n"
            "</parameter>\n"
        )
        result = json.loads(_qwen3_arg_converter(raw, partial=False))
        assert result["command"] == "ls -la /tmp"
        assert result["description"] == "List files"

    def test_two_multiline_params(self):
        from vllm.parser.qwen3 import (
            _qwen3_arg_converter,
        )

        raw = (
            "<parameter=a>\nfoo\nbar\n</parameter>\n"
            "<parameter=b>\nbaz\nqux\n</parameter>\n"
        )
        result = json.loads(_qwen3_arg_converter(raw, partial=False))
        assert result["a"] == "foo\nbar"
        assert result["b"] == "baz\nqux"

    def test_partial_multiline(self):
        from vllm.parser.qwen3 import (
            _qwen3_arg_converter,
        )

        raw = "<parameter=command>\nls -la</parameter>\n<parameter=desc>\npartial value"
        result = json.loads(_qwen3_arg_converter(raw, partial=True))
        assert result["command"] == "ls -la"
        assert result["desc"] == "partial value"

    def test_partial_value_with_angle_bracket(self):
        from vllm.parser.qwen3 import (
            _qwen3_arg_converter,
        )

        raw = "<parameter=expr>x<5"
        result = json.loads(_qwen3_arg_converter(raw, partial=True))
        assert result == {"expr": "x<5"}

    def test_partial_value_with_angle_bracket_and_complete_param(self):
        from vllm.parser.qwen3 import (
            _qwen3_arg_converter,
        )

        raw = "<parameter=city>Tokyo</parameter>\n<parameter=expr>x<5"
        result = json.loads(_qwen3_arg_converter(raw, partial=True))
        assert result == {"city": "Tokyo", "expr": "x<5"}


WRITE_CALL_HEAD = (
    "<tool_call>\n<function=write_file>\n"
    "<parameter=path>\n/repo/app.py\n</parameter>\n"
    "<parameter=mode>\n644\n</parameter>\n"
    "<parameter=content>\n"
)
WRITE_CALL_TAIL = "\n</parameter>\n</function>\n</tool_call>"
# Escapes, non-ASCII, blank lines and tag-like text that must stay inside
# the value, including prefixes of the closing and next-parameter tags.
CONTENT_LINE = 'if a < b > c: print("x\\y")  # </p> </param <parameter\té\n\n'
# A model stuck in a loop repeats closed parameters inside one call.
LOOP_HEAD = (
    "<tool_call>\n<function=write_file>\n<parameter=path>\n/repo/app.py\n</parameter>\n"
)
LOOP_PARAMS = (
    "<parameter=content>\na > b\n</parameter>\n<parameter=mode>\n644\n</parameter>\n"
)
LOOP_TAIL = "</function>\n</tool_call>"


class TestArgValueExtender:
    """The open parameter value streams without re-running the converter."""

    @pytest.fixture
    def write_tool(self):
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionToolsParam,
        )

        return ChatCompletionToolsParam(
            type="function",
            function={
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "mode": {"type": "integer"},
                        "content": {"type": "string"},
                    },
                },
            },
        )

    @pytest.mark.parametrize("use_schema", [False, True], ids=["no_schema", "schema"])
    @pytest.mark.parametrize("parser_name", ["qwen3", "mimo"])
    def test_long_call_streams_non_streaming_arguments(
        self, mock_tokenizer, mock_request, write_tool, use_schema, parser_name
    ):
        from vllm.parser.mimo import MiMoParser
        from vllm.parser.qwen3 import Qwen3Parser

        cls = MiMoParser if parser_name == "mimo" else Qwen3Parser
        mock_request.tools = [write_tool] if use_schema else []
        text = WRITE_CALL_HEAD + CONTENT_LINE * 200 + WRITE_CALL_TAIL

        def make_parser():
            return cls(mock_tokenizer, chat_template_kwargs={"enable_thinking": False})

        results = simulate_tool_streaming(
            make_parser(),
            mock_request,
            [text[i : i + 7] for i in range(0, len(text), 7)],
        )
        result = make_parser().extract_tool_calls(text, mock_request)

        assert collect_tool_arguments(results) == (
            result.tool_calls[0].function.arguments
        )
        # MiMo keeps the newlines around the value; the schema coerces both.
        mode = '"\\n644\\n"' if parser_name == "mimo" else '"644"'
        if use_schema:
            mode = "644"
        assert f'"mode": {mode},' in collect_tool_arguments(results)

    def test_conversions_do_not_grow_with_argument_length(
        self, mock_tokenizer, mock_request, write_tool
    ):
        mock_request.tools = [write_tool]
        base = qwen3_config(thinking=False)
        converter = base.arg_converter
        assert converter is not None

        def streaming_conversions(lines: int) -> int:
            calls = 0

            def counting_converter(raw_args: str, partial: bool) -> str:
                nonlocal calls
                calls += partial
                return converter(raw_args, partial)

            parser = ParserEngine(
                mock_tokenizer,
                parser_engine_config=dataclasses.replace(
                    base, arg_converter=counting_converter
                ),
            )
            text = WRITE_CALL_HEAD + CONTENT_LINE * lines + WRITE_CALL_TAIL
            simulate_tool_streaming(
                parser,
                mock_request,
                [text[i : i + 4] for i in range(0, len(text), 4)],
            )
            return calls

        assert streaming_conversions(lines=20) == streaming_conversions(lines=200)

    @pytest.mark.parametrize("size", [1, 7])
    def test_repeated_closed_params_stream_non_streaming_arguments(
        self, mock_tokenizer, mock_request, write_tool, size
    ):
        """Covers a duplicate open key and a second call sharing the first pair."""
        from vllm.parser.qwen3 import Qwen3Parser

        mock_request.tools = [write_tool]
        text = (
            LOOP_HEAD
            + LOOP_PARAMS * 20
            + "<parameter=content>\na > b"
            + WRITE_CALL_TAIL
            + LOOP_HEAD
            + LOOP_TAIL
        )

        def make_parser():
            return Qwen3Parser(
                mock_tokenizer, chat_template_kwargs={"enable_thinking": False}
            )

        results = simulate_tool_streaming(
            make_parser(),
            mock_request,
            [text[i : i + size] for i in range(0, len(text), size)],
        )
        result = make_parser().extract_tool_calls(text, mock_request)

        assert len(result.tool_calls) == 2
        assert collect_tool_arguments(results) == "".join(
            c.function.arguments for c in result.tool_calls
        )

    def test_closed_params_are_parsed_once(
        self, mock_tokenizer, mock_request, write_tool, monkeypatch
    ):
        """Streaming cost must not grow with the closed parameters already seen."""
        from vllm.parser import qwen3

        mock_request.tools = [write_tool]
        param_re = qwen3._PARAM_RE
        matches = 0

        class CountingPattern:
            def __getattr__(self, name):
                return getattr(param_re, name)

            def finditer(self, *args):
                nonlocal matches
                for match in param_re.finditer(*args):
                    matches += 1
                    yield match

            def sub(self, repl, *args):
                def count(match):
                    nonlocal matches
                    matches += 1
                    return repl

                return param_re.sub(count, *args)

        monkeypatch.setattr(qwen3, "_PARAM_RE", CountingPattern())
        text = LOOP_HEAD + LOOP_PARAMS * 200 + LOOP_TAIL
        simulate_tool_streaming(
            qwen3.Qwen3Parser(
                mock_tokenizer, chat_template_kwargs={"enable_thinking": False}
            ),
            mock_request,
            [text[i : i + 4] for i in range(0, len(text), 4)],
        )

        assert matches == len(param_re.findall(text))

    def test_value_closed_by_next_parameter_needs_that_parameter(self):
        from vllm.parser.qwen3 import _ClosedParams, _qwen3_arg_converter

        closed = _ClosedParams()
        _qwen3_arg_converter(
            "<parameter=path>\n/a.py\n<parameter=mode>\n6", True, closed
        )
        text = "<parameter=path>\n/a.py\n.bak\n</parameter>"
        assert _qwen3_arg_converter(text, False, closed) == _qwen3_arg_converter(
            text, False
        )

    def test_extender_follows_newline_trimming_and_split_end(self):
        from vllm.parser.qwen3 import _qwen3_arg_value_extender

        extend = _qwen3_arg_value_extender("<parameter=k>")
        assert extend is not None
        deltas = ["\n", 'a"\n', "b", "\n", "</param", "eter>"]
        expected = ["", 'a\\"', "\\nb", "", "\\n</param", None]
        assert [extend(d) for d in deltas] == expected

    def test_extender_stops_at_split_next_parameter(self):
        from vllm.parser.qwen3 import _qwen3_arg_value_extender

        extend = _qwen3_arg_value_extender("<parameter=k>x")
        assert extend is not None
        assert [extend(d) for d in ["< para", "meter ="]] == ["< para", None]

    @pytest.mark.parametrize(
        "raw_args",
        [
            "<parameter=k>x</parameter>",
            "<parameter=k",
            "<parameter=k>1</parameter><parameter=j>2</parameter><parameter=k>3",
        ],
        ids=["closed_value", "open_name", "repeated_key_not_last"],
    )
    def test_no_extender_unless_open_value_is_last(self, raw_args):
        from vllm.parser.qwen3 import _qwen3_arg_value_extender

        assert _qwen3_arg_value_extender(raw_args) is None


class TestSchemaAwareTypeCoercion:
    """Verify that _fix_arg_types corrects miscoerced values using the
    tool schema."""

    @pytest.fixture
    def tools(self):
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionToolsParam,
        )

        return [
            ChatCompletionToolsParam(
                type="function",
                function={
                    "name": "TaskUpdate",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "taskId": {"type": "string"},
                            "count": {"type": "integer"},
                            "ratio": {"type": "number"},
                            "flag": {"type": "string"},
                        },
                    },
                },
            )
        ]

    @pytest.fixture
    def parser_with_tools(self, mock_tokenizer, tools):
        return ParserEngine(
            mock_tokenizer,
            tools=tools,
            parser_engine_config=qwen3_config(thinking=False),
        )

    def test_string_param_not_coerced_to_int(self, parser_with_tools, mock_request):
        text = (
            "<tool_call>\n"
            "<function=TaskUpdate>\n"
            "<parameter=taskId>1</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser_with_tools.extract_tool_calls(text, mock_request)
        assert result.tools_called
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["taskId"] == "1"
        assert isinstance(args["taskId"], str)

    def test_string_param_not_coerced_to_bool(self, parser_with_tools, mock_request):
        text = (
            "<tool_call>\n"
            "<function=TaskUpdate>\n"
            "<parameter=flag>true</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser_with_tools.extract_tool_calls(text, mock_request)
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["flag"] == "true"
        assert isinstance(args["flag"], str)

    def test_int_param_still_coerced(self, parser_with_tools, mock_request):
        text = (
            "<tool_call>\n"
            "<function=TaskUpdate>\n"
            "<parameter=count>42</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser_with_tools.extract_tool_calls(text, mock_request)
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["count"] == 42
        assert isinstance(args["count"], int)

    def test_no_tools_keeps_strings(self, parser, mock_request):
        text = (
            "<tool_call>\n"
            "<function=TaskUpdate>\n"
            "<parameter=taskId>1</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["taskId"] == "1"
        assert isinstance(args["taskId"], str)

    def test_streaming_string_param_not_coerced(self, parser_with_tools, mock_request):
        chunks = [
            "<tool_call>\n",
            "<function=TaskUpdate>\n",
            "<parameter=taskId>1</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]
        results = simulate_tool_streaming(parser_with_tools, mock_request, chunks)
        args_str = collect_tool_arguments(results)
        args = json.loads(args_str)
        assert args["taskId"] == "1"
        assert isinstance(args["taskId"], str)


class TestAnyOfTypeCoercion:
    """Verify that _fix_arg_types handles union types (anyOf/oneOf)."""

    @pytest.fixture
    def tools_with_anyof(self):
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionToolsParam,
        )

        return [
            ChatCompletionToolsParam(
                type="function",
                function={
                    "name": "set_config",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "port": {
                                "anyOf": [
                                    {"type": "string"},
                                    {"type": "null"},
                                ],
                            },
                            "count": {"type": "integer"},
                        },
                    },
                },
            )
        ]

    @pytest.fixture
    def parser_with_anyof(self, mock_tokenizer, tools_with_anyof):
        return ParserEngine(
            mock_tokenizer,
            tools=tools_with_anyof,
            parser_engine_config=qwen3_config(thinking=False),
        )

    def test_anyof_string_param_not_coerced(self, parser_with_anyof, mock_request):
        """A param with anyOf including 'string' must not be coerced
        to integer."""
        text = (
            "<tool_call>\n"
            "<function=set_config>\n"
            "<parameter=port>8080</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser_with_anyof.extract_tool_calls(text, mock_request)
        assert result.tools_called
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["port"] == "8080"


class TestSchemaCoercionBoolNumberNull:
    """Verify that _fix_arg_types coerces string values to non-string
    schema types using coerce_to_schema_type."""

    @pytest.fixture
    def tools(self):
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionToolsParam,
        )

        return [
            ChatCompletionToolsParam(
                type="function",
                function={
                    "name": "configure",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "enabled": {"type": "boolean"},
                            "ratio": {"type": "number"},
                            "count": {"type": "integer"},
                            "value": {"type": ["integer", "null"]},
                            "label": {"type": "string"},
                        },
                    },
                },
            )
        ]

    @pytest.fixture
    def parser_with_tools(self, mock_tokenizer, tools):
        return ParserEngine(
            mock_tokenizer,
            tools=tools,
            parser_engine_config=qwen3_config(thinking=False),
        )

    def test_bool_param_coerced(self, parser_with_tools, mock_request):
        text = (
            "<tool_call>\n"
            "<function=configure>\n"
            "<parameter=enabled>true</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser_with_tools.extract_tool_calls(text, mock_request)
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["enabled"] is True
        assert isinstance(args["enabled"], bool)

    def test_number_param_whole_normalized(self, parser_with_tools, mock_request):
        text = (
            "<tool_call>\n"
            "<function=configure>\n"
            "<parameter=ratio>5.0</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser_with_tools.extract_tool_calls(text, mock_request)
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["ratio"] == 5
        assert isinstance(args["ratio"], int)

    def test_number_param_fractional(self, parser_with_tools, mock_request):
        text = (
            "<tool_call>\n"
            "<function=configure>\n"
            "<parameter=ratio>3.14</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser_with_tools.extract_tool_calls(text, mock_request)
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["ratio"] == pytest.approx(3.14)
        assert isinstance(args["ratio"], float)

    def test_null_coerced_when_in_schema(self, parser_with_tools, mock_request):
        text = (
            "<tool_call>\n"
            "<function=configure>\n"
            "<parameter=value>null</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser_with_tools.extract_tool_calls(text, mock_request)
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["value"] is None

    def test_null_stays_string_without_null_schema(
        self, parser_with_tools, mock_request
    ):
        text = (
            "<tool_call>\n"
            "<function=configure>\n"
            "<parameter=label>null</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser_with_tools.extract_tool_calls(text, mock_request)
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["label"] == "null"
        assert isinstance(args["label"], str)

    def test_streaming_bool_param_coerced(self, parser_with_tools, mock_request):
        chunks = [
            "<tool_call>\n",
            "<function=configure>\n",
            "<parameter=enabled>true</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]
        results = simulate_tool_streaming(parser_with_tools, mock_request, chunks)
        args_str = collect_tool_arguments(results)
        args = json.loads(args_str)
        assert args["enabled"] is True
        assert isinstance(args["enabled"], bool)

    def test_streaming_number_param_coerced(self, parser_with_tools, mock_request):
        chunks = [
            "<tool_call>\n",
            "<function=configure>\n",
            "<parameter=ratio>3.14</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]
        results = simulate_tool_streaming(parser_with_tools, mock_request, chunks)
        args_str = collect_tool_arguments(results)
        args = json.loads(args_str)
        assert args["ratio"] == pytest.approx(3.14)
        assert isinstance(args["ratio"], float)

    def test_streaming_matches_non_streaming_comprehensive(
        self, parser_with_tools, mock_request
    ):
        text = (
            "<tool_call>\n"
            "<function=configure>\n"
            "<parameter=enabled>true</parameter>\n"
            "<parameter=ratio>5.0</parameter>\n"
            "<parameter=count>42</parameter>\n"
            "<parameter=value>null</parameter>\n"
            "<parameter=label>hello</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        non_stream = parser_with_tools.extract_tool_calls(text, mock_request)
        ns_args = json.loads(non_stream.tool_calls[0].function.arguments)

        chunks = [line + "\n" for line in text.split("\n") if line]
        results = simulate_tool_streaming(parser_with_tools, mock_request, chunks)
        s_args = json.loads(collect_tool_arguments(results))

        assert s_args == ns_args
        assert ns_args == {
            "enabled": True,
            "ratio": 5,
            "count": 42,
            "value": None,
            "label": "hello",
        }


class TestNestedSchemaCoercion:
    """Verify that _fix_arg_types recurses into nested objects and arrays."""

    @pytest.fixture
    def tools(self):
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionToolsParam,
        )

        return [
            ChatCompletionToolsParam(
                type="function",
                function={
                    "name": "search",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "filters": {
                                "type": "object",
                                "properties": {
                                    "language": {"type": "string"},
                                    "min_stars": {"type": "integer"},
                                },
                            },
                            "tags": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "limits": {
                                "type": "array",
                                "items": {"type": "integer"},
                            },
                            "verbose": {"type": "boolean"},
                        },
                    },
                },
            ),
            ChatCompletionToolsParam(
                type="function",
                function={
                    "name": "AskUserQuestion",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "questions": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "question": {"type": "string"},
                                        "multiSelect": {
                                            "type": "boolean",
                                        },
                                        "answer": {
                                            "type": ["string", "null"],
                                        },
                                    },
                                },
                            },
                        },
                    },
                },
            ),
        ]

    @pytest.fixture
    def parser_with_tools(self, mock_tokenizer, tools):
        return ParserEngine(
            mock_tokenizer,
            tools=tools,
            parser_engine_config=qwen3_config(thinking=False),
        )

    def test_nested_object_coerced(self, parser_with_tools, mock_request):
        text = (
            "<tool_call>\n"
            "<function=search>\n"
            '<parameter=filters>{"language": "python",'
            ' "min_stars": 100}</parameter>\n'
            "</function>\n"
            "</tool_call>"
        )
        result = parser_with_tools.extract_tool_calls(text, mock_request)
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["filters"] == {"language": "python", "min_stars": 100}
        assert isinstance(args["filters"]["min_stars"], int)

    def test_nested_array_items_coerced(self, parser_with_tools, mock_request):
        text = (
            "<tool_call>\n"
            "<function=search>\n"
            "<parameter=limits>[10, 20, 30]</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser_with_tools.extract_tool_calls(text, mock_request)
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["limits"] == [10, 20, 30]
        assert all(isinstance(v, int) for v in args["limits"])

    def test_nested_string_array_not_coerced(self, parser_with_tools, mock_request):
        text = (
            "<tool_call>\n"
            "<function=search>\n"
            '<parameter=tags>["ml", "42"]</parameter>\n'
            "</function>\n"
            "</tool_call>"
        )
        result = parser_with_tools.extract_tool_calls(text, mock_request)
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args["tags"] == ["ml", "42"]
        assert all(isinstance(v, str) for v in args["tags"])

    def test_array_of_objects_with_bool_and_null_coerced(
        self, parser_with_tools, mock_request
    ):
        text = (
            "<tool_call>\n"
            "<function=AskUserQuestion>\n"
            "<parameter=questions>"
            '[{"question": "Pick a color",'
            ' "multiSelect": false, "answer": null}]'
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser_with_tools.extract_tool_calls(text, mock_request)
        args = json.loads(result.tool_calls[0].function.arguments)
        questions = args["questions"]
        assert isinstance(questions, list)
        assert len(questions) == 1
        assert questions[0]["question"] == "Pick a color"
        assert questions[0]["multiSelect"] is False
        assert questions[0]["answer"] is None

    def test_streaming_array_of_objects_with_bool_and_null_coerced(
        self, parser_with_tools, mock_request
    ):
        chunks = [
            "<tool_call>\n",
            "<function=AskUserQuestion>\n",
            '<parameter=questions>[{"question": "Pick a color",',
            ' "multiSelect": false, "answer": null}]',
            "</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]
        results = simulate_tool_streaming(parser_with_tools, mock_request, chunks)
        args_str = collect_tool_arguments(results)
        args = json.loads(args_str)
        questions = args["questions"]
        assert isinstance(questions, list)
        assert len(questions) == 1
        assert questions[0]["question"] == "Pick a color"
        assert questions[0]["multiSelect"] is False
        assert questions[0]["answer"] is None


@pytest.mark.parametrize("value", ["\n北京 &amp;\n", "null", "42", "", "a\nb"])
@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
def test_mimo_preserves_verbatim_parameter_values(
    mock_tokenizer, mock_request, value, chunk_size
):
    from vllm.parser.mimo import MiMoParser

    text = (
        f"<tool_call><function=run><parameter=text>{value}</parameter>"
        "</function></tool_call>"
    )
    parser = MiMoParser(mock_tokenizer, chat_template_kwargs={"enable_thinking": False})
    result = parser.extract_tool_calls(text, mock_request)
    assert json.loads(result.tool_calls[0].function.arguments) == {"text": value}
    parser = MiMoParser(mock_tokenizer, chat_template_kwargs={"enable_thinking": False})
    results = simulate_tool_streaming(
        parser,
        mock_request,
        [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)],
    )
    assert collect_function_name(results) == "run"
    assert json.loads(collect_tool_arguments(results)) == {"text": value}


class TestEmbeddedClosingTags:
    """Regression tests for #74094: embedded XML closing tags inside parameter
    values must not truncate arguments or leak residue into streaming content,
    and batch/streaming outputs must match for both Qwen3 and Qwen4 tool
    parsers.
    """

    @staticmethod
    def _tokenize_with_special_ids(
        text: str,
        vocab: dict[str, int],
        *,
        piece_size: int = 3,
    ) -> list[tuple[str, list[int]]]:
        """Simulate HF BPE encode(add_special_tokens=False): every literal
        `<tool_call>` / `</tool_call>` becomes its special token ID while all
        other text is split into `piece_size`-char chunks with ordinary IDs.
        """
        import regex as re

        parts = re.split(r"(<tool_call>|</tool_call>)", text)
        chunks: list[tuple[str, list[int]]] = []
        next_id = 1000
        for part in parts:
            if not part:
                continue
            if part in vocab:
                chunks.append((part, [vocab[part]]))
            else:
                for i in range(0, len(part), piece_size):
                    chunks.append((part[i : i + piece_size], [next_id]))
                    next_id += 1
        return chunks

    @staticmethod
    def _stream_chunks(
        parser,
        request,
        chunks: list[tuple[str, list[int]]],
        *,
        finish: bool = False,
    ) -> tuple[str, list[tuple[str, dict]]]:
        prev_text = ""
        prev_ids: list[int] = []
        content_parts: list[str] = []
        calls: dict[int, dict[str, str]] = {}

        def _consume(delta) -> None:
            if delta is None:
                return
            if delta.content:
                content_parts.append(delta.content)
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    entry = calls.setdefault(tc.index, {"name": "", "arguments": ""})
                    if tc.function is not None:
                        if tc.function.name:
                            entry["name"] += tc.function.name
                        if tc.function.arguments:
                            entry["arguments"] += tc.function.arguments

        for delta_text, delta_ids in chunks:
            curr_text = prev_text + delta_text
            curr_ids = prev_ids + delta_ids
            _consume(
                parser.extract_tool_calls_streaming(
                    prev_text,
                    curr_text,
                    delta_text,
                    prev_ids,
                    curr_ids,
                    delta_ids,
                    request,
                )
            )
            prev_text = curr_text
            prev_ids = curr_ids

        # Tool call arguments must already be complete JSON before finish().
        ordered = [
            (calls[idx]["name"], json.loads(calls[idx]["arguments"]))
            for idx in sorted(calls)
        ]
        if finish:
            _consume(parser.finish_streaming())
            ordered = [
                (calls[idx]["name"], json.loads(calls[idx]["arguments"]))
                for idx in sorted(calls)
            ]
        return "".join(content_parts), ordered

    @staticmethod
    def _run_batch_and_stream_parity(
        parser_cls,
        tokenizer,
        request,
        text: str,
        *,
        expected_content: str | None,
        expected_calls: list[tuple[str, dict]],
        tools=None,
    ) -> None:
        vocab = tokenizer.get_vocab()

        batch_parser = parser_cls(tokenizer, tools=tools)
        batch_res = batch_parser.extract_tool_calls(text, request)
        assert batch_res.tools_called is bool(expected_calls)
        assert batch_res.content == expected_content
        batch_calls = [
            (tc.function.name, json.loads(tc.function.arguments))
            for tc in batch_res.tool_calls
        ]
        assert batch_calls == expected_calls

        expected_stream_content = expected_content or ""

        # 1. Special token IDs for every <tool_call> / </tool_call> (HF BPE)
        for piece_size in (1, 3, 4, 7, 16):
            sp = parser_cls(tokenizer, tools=tools)
            chunks = TestEmbeddedClosingTags._tokenize_with_special_ids(
                text, vocab, piece_size=piece_size
            )
            stream_content, stream_calls = TestEmbeddedClosingTags._stream_chunks(
                sp, request, chunks
            )
            assert stream_content == expected_stream_content
            assert stream_calls == expected_calls

        # 2. Pure char-by-char and multi-char chunking without token IDs
        for chunk_size in (1, 4, 5, 16):
            sp = parser_cls(tokenizer, tools=tools)
            chunks = [
                (text[i : i + chunk_size], []) for i in range(0, len(text), chunk_size)
            ]
            # Multi-char chunks can land `</tool_call>` and trailing text in
            # the same delta, where ParserEngine defers post-tool content until
            # the next delta or finish_streaming().
            stream_content, stream_calls = TestEmbeddedClosingTags._stream_chunks(
                sp, request, chunks, finish=chunk_size > 1
            )
            assert stream_content == expected_stream_content
            assert stream_calls == expected_calls

    @pytest.mark.parametrize("parser_name", ["qwen3", "qwen4"])
    def test_issue_74094_embedded_closing_tags(
        self, mock_tokenizer, mock_request, parser_name
    ):
        """Exact #74094 reproducer: print("</parameter></function></tool_call>")."""
        from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser
        from vllm.tool_parsers.qwen4_engine_tool_parser import Qwen4EngineToolParser

        parser_cls = (
            Qwen3EngineToolParser if parser_name == "qwen3" else Qwen4EngineToolParser
        )
        text = (
            "<tool_call>\n"
            "<function=run_code>\n"
            "<parameter=code>\n"
            'print("</parameter></function></tool_call>")\n'
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        self._run_batch_and_stream_parity(
            parser_cls,
            mock_tokenizer,
            mock_request,
            text,
            expected_content=None,
            expected_calls=[
                ("run_code", {"code": 'print("</parameter></function></tool_call>")'})
            ],
        )

    @pytest.mark.parametrize("parser_name", ["qwen3", "qwen4"])
    @pytest.mark.parametrize(
        "name,text,expected_calls",
        [
            (
                "embedded_param_end_followed_by_text",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    'print("</parameter>")\n'
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                [("run_code", {"code": 'print("</parameter>")'})],
            ),
            (
                "embedded_param_end_multiline_and_next_param",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    's = """\n'
                    "</parameter>\n"
                    '"""\n'
                    "</parameter>\n"
                    "<parameter=lang>python</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                [
                    (
                        "run_code",
                        {"code": 's = """\n</parameter>\n"""', "lang": "python"},
                    )
                ],
            ),
            (
                "embedded_param_and_func_end_multiline",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    's = """\n'
                    "</parameter>\n"
                    "</function>\n"
                    '"""\n'
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                [("run_code", {"code": 's = """\n</parameter>\n</function>\n"""'})],
            ),
            (
                "embedded_func_end_only",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    'print("</function>")\n'
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                [("run_code", {"code": 'print("</function>")'})],
            ),
            (
                "embedded_func_and_tool_end_without_param_end",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    'print("</function></tool_call>")\n'
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                [("run_code", {"code": 'print("</function></tool_call>")'})],
            ),
            (
                "embedded_all_three_with_internal_newlines",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    'print("</parameter>\n</function>\n</tool_call>")\n'
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                [
                    (
                        "run_code",
                        {"code": 'print("</parameter>\n</function>\n</tool_call>")'},
                    )
                ],
            ),
            (
                "embedded_all_three_inline_param",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    '<parameter=code>print("</parameter></function></tool_call>")'
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                [
                    (
                        "run_code",
                        {"code": 'print("</parameter></function></tool_call>")'},
                    )
                ],
            ),
            (
                "embedded_double_param_end_and_false_opener_prefix",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    'a = "</parameter></parameter>"\n'
                    'b = "</parameter>\n<params>"\n'
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                [
                    (
                        "run_code",
                        {
                            "code": (
                                'a = "</parameter></parameter>"\n'
                                'b = "</parameter>\n<params>"'
                            )
                        },
                    )
                ],
            ),
            (
                "literal_param_end_as_entire_value",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    "</parameter>\n"
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                [("run_code", {"code": "</parameter>"})],
            ),
            (
                "multiple_embedded_sequences_and_multiple_calls",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    'a = "</parameter></function></tool_call>"\n'
                    'b = "</parameter></function></tool_call>"\n'
                    "</parameter>\n"
                    "<parameter=lang>\n"
                    "python\n"
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>\n"
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    'print("</parameter>")\n'
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                [
                    (
                        "run_code",
                        {
                            "code": (
                                'a = "</parameter></function></tool_call>"\n'
                                'b = "</parameter></function></tool_call>"'
                            ),
                            "lang": "python",
                        },
                    ),
                    ("run_code", {"code": 'print("</parameter>")'}),
                ],
            ),
            (
                "empty_params_remain_supported",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=a></parameter>\n"
                    "<parameter=b>\n\n</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                [("run_code", {"a": "", "b": ""})],
            ),
        ],
        ids=lambda v: v if isinstance(v, str) and "\n" not in v else "",
    )
    def test_embedded_closing_tag_variants(
        self, mock_tokenizer, mock_request, parser_name, name, text, expected_calls
    ):
        from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser
        from vllm.tool_parsers.qwen4_engine_tool_parser import Qwen4EngineToolParser

        parser_cls = (
            Qwen3EngineToolParser if parser_name == "qwen3" else Qwen4EngineToolParser
        )
        self._run_batch_and_stream_parity(
            parser_cls,
            mock_tokenizer,
            mock_request,
            text,
            expected_content=None,
            expected_calls=expected_calls,
        )

    @pytest.mark.parametrize("parser_name", ["qwen3", "qwen4"])
    def test_embedded_tags_with_typed_schema_params(
        self, mock_tokenizer, mock_request, parser_name
    ):
        """Non-string JSON schema parameters coerce cleanly alongside embedded
        XML tags in string parameters."""
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionToolsParam,
        )
        from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser
        from vllm.tool_parsers.qwen4_engine_tool_parser import Qwen4EngineToolParser

        tools = [
            ChatCompletionToolsParam(
                type="function",
                function={
                    "name": "run_code",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "timeout": {"type": "integer"},
                            "code": {"type": "string"},
                            "debug": {"type": "boolean"},
                            "meta": {"type": "object"},
                            "tags": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
            )
        ]
        mock_request.tools = tools
        parser_cls = (
            Qwen3EngineToolParser if parser_name == "qwen3" else Qwen4EngineToolParser
        )
        text = (
            "<tool_call>\n"
            "<function=run_code>\n"
            "<parameter=timeout>30</parameter>\n"
            "<parameter=code>\n"
            'print("</parameter></function></tool_call>")\n'
            "</parameter>\n"
            "<parameter=debug>true</parameter>\n"
            '<parameter=meta>{"env": "test"}</parameter>\n'
            '<parameter=tags>["a", "b"]</parameter>\n'
            "</function>\n"
            "</tool_call>"
        )
        self._run_batch_and_stream_parity(
            parser_cls,
            mock_tokenizer,
            mock_request,
            text,
            expected_content=None,
            expected_calls=[
                (
                    "run_code",
                    {
                        "timeout": 30,
                        "code": 'print("</parameter></function></tool_call>")',
                        "debug": True,
                        "meta": {"env": "test"},
                        "tags": ["a", "b"],
                    },
                )
            ],
            tools=tools,
        )

    @pytest.mark.parametrize("parser_name", ["qwen3", "qwen4"])
    def test_surrounding_text_before_and_after_tool_calls(
        self, mock_tokenizer, mock_request, parser_name
    ):
        """Genuine user-facing text before and after `</tool_call>` is still
        emitted cleanly in both batch and streaming modes."""
        from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser
        from vllm.tool_parsers.qwen4_engine_tool_parser import Qwen4EngineToolParser

        parser_cls = (
            Qwen3EngineToolParser if parser_name == "qwen3" else Qwen4EngineToolParser
        )
        text = (
            "Running the snippet now.\n"
            "<tool_call>\n"
            "<function=run_code>\n"
            "<parameter=code>\n"
            'print("</parameter></function></tool_call>")\n'
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "Execution complete."
        )
        self._run_batch_and_stream_parity(
            parser_cls,
            mock_tokenizer,
            mock_request,
            text,
            expected_content="Running the snippet now.\n\nExecution complete.",
            expected_calls=[
                ("run_code", {"code": 'print("</parameter></function></tool_call>")'})
            ],
        )

        # Also verify post-tool text alone (without pre-tool text) across
        # closing-tag layouts both with and without newlines between tags.
        for post_only in (
            (
                "<tool_call>\n"
                "<function=get_weather>\n"
                "<parameter=city>Tokyo</parameter>\n"
                "</function>\n"
                "</tool_call>Done!"
            ),
            (
                "<tool_call>\n"
                "<function=get_weather>\n"
                "<parameter=city>Tokyo</parameter>\n"
                "</function></tool_call>Done!"
            ),
            (
                "<tool_call>\n"
                "<function=get_weather>\n"
                "<parameter=city>\nTokyo\n</parameter>\n"
                "</function></tool_call>Done!"
            ),
            (
                "<tool_call>\n"
                "<function=get_weather>\n"
                "<parameter=city>Tokyo</parameter>"
                "</function></tool_call>Done!"
            ),
            (
                "<tool_call>\n"
                "<function=get_weather>\n"
                "<parameter=city>\nTokyo\n</parameter>"
                "</function></tool_call>Done!"
            ),
            (
                "<tool_call>\n"
                "<function=get_weather>\n"
                "<parameter=city>Tokyo</parameter>"
                "</function>\n</tool_call>Done!"
            ),
        ):
            self._run_batch_and_stream_parity(
                parser_cls,
                mock_tokenizer,
                mock_request,
                post_only,
                expected_content="Done!",
                expected_calls=[("get_weather", {"city": "Tokyo"})],
            )

        # Also verify `</function></tool_call>\nDone!` (newline before post text).
        post_nl_done = (
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Tokyo</parameter>\n"
            "</function></tool_call>\nDone!"
        )
        batch_res = parser_cls(mock_tokenizer).extract_tool_calls(
            post_nl_done, mock_request
        )
        assert batch_res.tools_called is True
        assert batch_res.content == "Done!"
        assert [
            (tc.function.name, json.loads(tc.function.arguments))
            for tc in batch_res.tool_calls
        ] == [("get_weather", {"city": "Tokyo"})]
        vocab = mock_tokenizer.get_vocab()
        for piece_size in (1, 4, 16):
            sp = parser_cls(mock_tokenizer)
            chunks = self._tokenize_with_special_ids(
                post_nl_done, vocab, piece_size=piece_size
            )
            sc, scalls = self._stream_chunks(sp, mock_request, chunks)
            assert sc.strip() == "Done!"
            assert scalls == [("get_weather", {"city": "Tokyo"})]

    @pytest.mark.parametrize("parser_name", ["qwen3", "qwen4"])
    @pytest.mark.parametrize(
        "name,text,expected_content,expected_calls",
        [
            (
                "no_nl_func_tool_at_eof",
                (
                    "<tool_call>\n"
                    "<function=get_weather>\n"
                    "<parameter=city>Tokyo</parameter>\n"
                    "</function></tool_call>"
                ),
                None,
                [("get_weather", {"city": "Tokyo"})],
            ),
            (
                "compact_all_closers_at_eof",
                (
                    "<tool_call>\n"
                    "<function=get_weather>\n"
                    "<parameter=city>Tokyo</parameter>"
                    "</function></tool_call>"
                ),
                None,
                [("get_weather", {"city": "Tokyo"})],
            ),
            (
                "spaces_between_closers",
                (
                    "<tool_call>\n"
                    "<function=get_weather>\n"
                    "<parameter=city>Tokyo</parameter> </function> </tool_call>Done!"
                ),
                "Done!",
                [("get_weather", {"city": "Tokyo"})],
            ),
            (
                "no_param_no_nl_func_tool",
                "<tool_call>\n<function=refresh>\n</function></tool_call>Done!",
                "Done!",
                [("refresh", {})],
            ),
            (
                "no_param_compact_closers",
                "<tool_call>\n<function=refresh></function></tool_call>Done!",
                "Done!",
                [("refresh", {})],
            ),
            (
                "compact_closers_with_apostrophe_and_quotes",
                (
                    "<tool_call>\n"
                    "<function=say>\n"
                    "<parameter=a>It's Tokyo</parameter>\n"
                    '<parameter=b>5" pipe</parameter>\n'
                    '<parameter=c>He said "hi"</parameter>'
                    "</function></tool_call>Done!"
                ),
                "Done!",
                [("say", {"a": "It's Tokyo", "b": '5" pipe', "c": 'He said "hi"'})],
            ),
            (
                "embedded_tags_inside_no_nl_func_tool",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    'print("</parameter></function></tool_call>")\n'
                    "</parameter>\n"
                    "</function></tool_call>Done!"
                ),
                "Done!",
                [
                    (
                        "run_code",
                        {"code": 'print("</parameter></function></tool_call>")'},
                    )
                ],
            ),
            (
                "embedded_tags_inside_compact_closers",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    'print("</parameter></function></tool_call>")\n'
                    "</parameter></function></tool_call>Done!"
                ),
                "Done!",
                [
                    (
                        "run_code",
                        {"code": 'print("</parameter></function></tool_call>")'},
                    )
                ],
            ),
            (
                "embedded_tags_in_compact_inline_call",
                (
                    "<tool_call><function=run_code>"
                    '<parameter=code>print("</parameter></function></tool_call>")'
                    "</parameter></function></tool_call>Done!"
                ),
                "Done!",
                [
                    (
                        "run_code",
                        {"code": 'print("</parameter></function></tool_call>")'},
                    )
                ],
            ),
            (
                "embedded_triple_quoted_multiline_tags_with_special_ids",
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    's = """\n'
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>\n"
                    '"""\n'
                    "</parameter>\n"
                    "</function></tool_call>Done!"
                ),
                "Done!",
                [
                    (
                        "run_code",
                        {
                            "code": (
                                's = """\n</parameter>\n</function>\n</tool_call>\n"""'
                            )
                        },
                    )
                ],
            ),
        ],
        ids=lambda v: v if isinstance(v, str) and "\n" not in v else "",
    )
    def test_closing_tag_whitespace_layouts(
        self,
        mock_tokenizer,
        mock_request,
        parser_name,
        name,
        text,
        expected_content,
        expected_calls,
    ):
        """Structural closing tags must work with or without intervening
        whitespace/newlines while preserving embedded closing tags inside
        parameter values."""
        from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser
        from vllm.tool_parsers.qwen4_engine_tool_parser import Qwen4EngineToolParser

        parser_cls = (
            Qwen3EngineToolParser if parser_name == "qwen3" else Qwen4EngineToolParser
        )
        self._run_batch_and_stream_parity(
            parser_cls,
            mock_tokenizer,
            mock_request,
            text,
            expected_content=expected_content,
            expected_calls=expected_calls,
        )

    @pytest.mark.parametrize("parser_name", ["qwen3", "qwen4"])
    @pytest.mark.parametrize("tokens_per_chunk", [1, 4, 16])
    @pytest.mark.parametrize(
        "text,expected_content,expected_calls",
        [
            (
                (
                    "<tool_call>\n"
                    "<function=get_weather>\n"
                    "<parameter=city>Tokyo</parameter>\n"
                    "</function>\n"
                    "</tool_call>Done!"
                ),
                "Done!",
                [("get_weather", {"city": "Tokyo"})],
            ),
            (
                (
                    "<tool_call>\n"
                    "<function=get_weather>\n"
                    "<parameter=city>Tokyo</parameter>\n"
                    "</function></tool_call>Done!"
                ),
                "Done!",
                [("get_weather", {"city": "Tokyo"})],
            ),
            (
                (
                    "<tool_call>\n"
                    "<function=get_weather>\n"
                    "<parameter=city>\nTokyo\n</parameter>\n"
                    "</function></tool_call>Done!"
                ),
                "Done!",
                [("get_weather", {"city": "Tokyo"})],
            ),
            (
                (
                    "<tool_call>\n"
                    "<function=get_weather>\n"
                    "<parameter=city>Tokyo</parameter>"
                    "</function></tool_call>Done!"
                ),
                "Done!",
                [("get_weather", {"city": "Tokyo"})],
            ),
            (
                (
                    "<tool_call>\n"
                    "<function=run_code>\n"
                    "<parameter=code>\n"
                    'print("</parameter></function></tool_call>")\n'
                    "</parameter>\n"
                    "</function></tool_call>Done!"
                ),
                "Done!",
                [
                    (
                        "run_code",
                        {"code": 'print("</parameter></function></tool_call>")'},
                    )
                ],
            ),
        ],
    )
    def test_multi_token_chunk_streaming_closing_layouts(
        self,
        mock_request,
        parser_name,
        tokens_per_chunk,
        text,
        expected_content,
        expected_calls,
    ):
        """Grouped 1-/4-/16-token chunks (including special `<tool_call>` /
        `</tool_call>` token IDs mixed with ordinary tokens in the same delta)
        must parse both closing-tag layouts cleanly."""
        import regex as re

        from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser
        from vllm.tool_parsers.qwen4_engine_tool_parser import Qwen4EngineToolParser

        parser_cls = (
            Qwen3EngineToolParser if parser_name == "qwen3" else Qwen4EngineToolParser
        )

        # Build a self-consistent token vocabulary with special tool tokens.
        vocab: dict[str, int] = {TOOL_CALL_START: 151657, TOOL_CALL_END: 151658}
        id_to_text: dict[int, str] = {
            151657: TOOL_CALL_START,
            151658: TOOL_CALL_END,
        }
        parts = re.split(
            r"(<tool_call>|</tool_call>|\n|</function>|</parameter>"
            r"|<function=|<parameter=|>|Done|!|Tokyo|city|get_weather"
            r"|run_code|code|print)",
            text,
        )
        encoded: list[tuple[str, int]] = []
        next_id = 1000
        for part in parts:
            if not part:
                continue
            if part in vocab:
                encoded.append((part, vocab[part]))
            else:
                for i in range(0, len(part), 2):
                    piece = part[i : i + 2]
                    if piece not in vocab:
                        vocab[piece] = next_id
                        id_to_text[next_id] = piece
                        next_id += 1
                    encoded.append((piece, vocab[piece]))

        tok = make_mock_tokenizer(
            vocab, special_tokens=[TOOL_CALL_START, TOOL_CALL_END]
        )
        tok.decode.side_effect = lambda ids: "".join(id_to_text[i] for i in ids)

        chunks = [
            (
                "".join(t for t, _ in encoded[i : i + tokens_per_chunk]),
                [tid for _, tid in encoded[i : i + tokens_per_chunk]],
            )
            for i in range(0, len(encoded), tokens_per_chunk)
        ]

        sp = parser_cls(tok)
        stream_content, stream_calls = self._stream_chunks(
            sp, mock_request, chunks, finish=True
        )
        assert stream_content == expected_content
        assert stream_calls == expected_calls

    @pytest.mark.parametrize("parser_name", ["qwen3", "qwen4"])
    def test_subword_inner_tool_end_preserves_multiline_embedded_tags(
        self, mock_tokenizer, mock_request, parser_name
    ):
        """When inner `</tool_call>` arrives as ordinary subword tokens (not
        the special `</tool_call>` control ID), even multiline embedded
        `</parameter>\\n</function>\\n</tool_call>` stays inside the value."""
        from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser
        from vllm.tool_parsers.qwen4_engine_tool_parser import Qwen4EngineToolParser

        parser_cls = (
            Qwen3EngineToolParser if parser_name == "qwen3" else Qwen4EngineToolParser
        )
        vocab = mock_tokenizer.get_vocab()
        chunks = [
            ("<tool_call>", [vocab[TOOL_CALL_START]]),
            ("\n<function=run_code>\n<parameter=code>\n", [10]),
            ('s = """\n', [11]),
            ("</param", [12]),
            ("eter>\n", [13]),
            ("</function>\n", [14]),
            ("</tool_call>\n", [15]),  # ordinary subword token ID, not TOOL_END
            ('"""\n', [16]),
            ("</parameter>\n", [17]),
            ("</function>\n", [18]),
            ("</tool_call>", [vocab[TOOL_CALL_END]]),
        ]
        sp = parser_cls(mock_tokenizer)
        stream_content, stream_calls = self._stream_chunks(sp, mock_request, chunks)
        assert stream_content == ""
        assert stream_calls == [
            (
                "run_code",
                {"code": 's = """\n</parameter>\n</function>\n</tool_call>\n"""'},
            )
        ]

    @pytest.mark.parametrize("parser_name", ["qwen3", "qwen4"])
    def test_parser_reuse_does_not_leak_closed_param_cache(
        self, mock_tokenizer, mock_request, parser_name
    ):
        """Reusing one parser instance across calls whose raw args share a
        prefix up to an earlier `</parameter>` must not reuse a stale cache."""
        from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser
        from vllm.tool_parsers.qwen4_engine_tool_parser import Qwen4EngineToolParser

        parser_cls = (
            Qwen3EngineToolParser if parser_name == "qwen3" else Qwen4EngineToolParser
        )
        p = parser_cls(mock_tokenizer)
        first = (
            "<tool_call>\n<function=run_code>\n"
            '<parameter=code>\nprint("\n</parameter>\n'
            "</function>\n</tool_call>"
        )
        second = (
            "<tool_call>\n<function=run_code>\n"
            '<parameter=code>\nprint("\n</parameter>\n")\n</parameter>\n'
            "</function>\n</tool_call>"
        )
        res1 = p.extract_tool_calls(first, mock_request)
        res2 = p.extract_tool_calls(second, mock_request)
        assert json.loads(res1.tool_calls[0].function.arguments) == {"code": 'print("'}
        assert json.loads(res2.tool_calls[0].function.arguments) == {
            "code": 'print("\n</parameter>\n")'
        }

    @pytest.mark.parametrize(
        "text,expected_content,expected_args",
        [
            (
                (
                    "<tool_call><function=run>"
                    '<parameter=text>print("</parameter>")</parameter>'
                    "</function></tool_call>"
                ),
                None,
                {"text": 'print("</parameter>")'},
            ),
            (
                (
                    "<tool_call><function=run>"
                    '<parameter=text>print("</parameter></function></tool_call>")'
                    "</parameter></function></tool_call>Done!"
                ),
                "Done!",
                {"text": 'print("</parameter></function></tool_call>")'},
            ),
            (
                (
                    "<tool_call>\n<function=run>\n"
                    "<parameter=text>Tokyo</parameter>\n"
                    "</function></tool_call>Done!"
                ),
                "Done!",
                {"text": "Tokyo"},
            ),
        ],
    )
    def test_mimo_embedded_param_end(
        self, mock_tokenizer, mock_request, text, expected_content, expected_args
    ):
        from vllm.parser.mimo import MiMoParser

        batch_res = MiMoParser(
            mock_tokenizer, chat_template_kwargs={"enable_thinking": False}
        ).extract_tool_calls(text, mock_request)
        assert batch_res.content == expected_content
        assert json.loads(batch_res.tool_calls[0].function.arguments) == expected_args
        vocab = mock_tokenizer.get_vocab()
        for piece_size in (1, 4, 16):
            sp = MiMoParser(
                mock_tokenizer, chat_template_kwargs={"enable_thinking": False}
            )
            chunks = self._tokenize_with_special_ids(text, vocab, piece_size=piece_size)
            stream_content, stream_calls = self._stream_chunks(sp, mock_request, chunks)
            assert stream_content == (expected_content or "")
            assert stream_calls == [("run", expected_args)]

        for chunk_size in (1, 4, 16):
            sp = MiMoParser(
                mock_tokenizer, chat_template_kwargs={"enable_thinking": False}
            )
            chunks = [
                (text[i : i + chunk_size], []) for i in range(0, len(text), chunk_size)
            ]
            stream_content, stream_calls = self._stream_chunks(
                sp, mock_request, chunks, finish=chunk_size > 1
            )
            assert stream_content == (expected_content or "")
            assert stream_calls == [("run", expected_args)]
