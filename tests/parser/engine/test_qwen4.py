# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Qwen4 tool-call parser."""

from __future__ import annotations

import json

import pytest

from tests.parser.engine.conftest import make_mock_tokenizer
from vllm.entrypoints.generate.base.protocol import FunctionDefinition
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.parser.parser_manager import ParserManager
from vllm.parser.qwen3 import (
    THINK_END,
    THINK_START,
    TOOL_CALL_END,
    TOOL_CALL_START,
)
from vllm.parser.qwen4 import Qwen4Parser

_VOCAB = {
    THINK_START: 1000,
    THINK_END: 1001,
    TOOL_CALL_START: 1002,
    TOOL_CALL_END: 1003,
}
_SPECIAL_TOKENS = (TOOL_CALL_START, TOOL_CALL_END, THINK_START, THINK_END)


def _tokenize_qwen4(text: str) -> list[tuple[str, int]]:
    """Split *text* into `(piece, token_id)` pairs with special-token IDs."""
    tokens: list[tuple[str, int]] = []
    pos = 0
    while pos < len(text):
        for tok in _SPECIAL_TOKENS:
            if text.startswith(tok, pos):
                tokens.append((tok, _VOCAB[tok]))
                pos += len(tok)
                break
        else:
            ch = text[pos]
            tokens.append((ch, ord(ch)))
            pos += 1
    return tokens


def _stream_qwen4(
    parser: Qwen4Parser,
    request: ChatCompletionRequest,
    text: str,
    chunk_size: int,
) -> tuple[str, list[tuple[str, str]]]:
    """Stream *text* through `parse_delta` in chunks of *chunk_size* tokens."""
    tokens = _tokenize_qwen4(text)
    chunks = [tokens[i : i + chunk_size] for i in range(0, len(tokens), chunk_size)]

    content_parts: list[str] = []
    calls: dict[int, list[str]] = {}
    names: dict[int, str] = {}

    for idx, chunk in enumerate(chunks):
        delta = parser.parse_delta(
            "".join(piece for piece, _ in chunk),
            [tid for _, tid in chunk],
            request,
            finished=idx == len(chunks) - 1,
        )
        if delta is None:
            continue
        if delta.content:
            content_parts.append(delta.content)
        for tc in delta.tool_calls or ():
            if tc.function is None:
                continue
            if tc.function.name:
                names[tc.index] = tc.function.name
            if tc.function.arguments:
                calls.setdefault(tc.index, []).append(tc.function.arguments)

    ordered = [
        (names.get(i, ""), "".join(calls.get(i, [])))
        for i in sorted(set(names) | set(calls))
    ]
    return "".join(content_parts), ordered


def _make_parser() -> Qwen4Parser:
    return Qwen4Parser(
        make_mock_tokenizer(_VOCAB),
        chat_template_kwargs={"thinking": False},
    )


def _assert_parse_and_stream(
    request: ChatCompletionRequest,
    text: str,
    expected: list[tuple[str, dict[str, str]]],
    chunk_size: int,
) -> None:
    token_ids = [tid for _, tid in _tokenize_qwen4(text)]
    _, content, tool_calls = _make_parser().parse(
        text,
        request,
        enable_auto_tools=True,
        model_output_token_ids=token_ids,
    )
    assert (content or "").strip() == ""
    assert tool_calls is not None and len(tool_calls) == len(expected)
    for call, (exp_name, exp_args) in zip(tool_calls, expected):
        assert call.name == exp_name
        assert json.loads(call.arguments) == exp_args

    streamed_content, streamed = _stream_qwen4(
        _make_parser(), request, text, chunk_size
    )
    assert streamed_content.strip() == ""
    assert len(streamed) == len(expected)
    for (name, args_json), (exp_name, exp_args) in zip(streamed, expected):
        assert name == exp_name
        assert json.loads(args_json) == exp_args


@pytest.fixture
def qwen4_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="qwen4",
        messages=[{"role": "user", "content": "hi"}],
        tool_choice="auto",
    )


class TestQwen4LiteralFunctionEnd:
    """Literal `</function>` inside tool-call arguments must not end the call."""

    _SINGLE_LITERAL = (
        "<tool_call>\n"
        "<function=run_shell>\n"
        "<parameter=command>\n"
        "cat <<'EOF' > api.xml\n"
        "<doc><function>main</function></doc>\n"
        "EOF\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    _SINGLE_EXPECTED = (
        "cat <<'EOF' > api.xml\n<doc><function>main</function></doc>\nEOF"
    )

    _MULTIPLE_LITERALS = (
        "<tool_call>\n"
        "<function=write_file>\n"
        "<parameter=path>\n"
        "spec.xml\n"
        "</parameter>\n"
        "<parameter=content>\n"
        "<item><function>alpha</function></item>\n"
        "<item><function>beta</function></item>\n"
        "</function>\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    _MULTIPLE_EXPECTED = (
        "<item><function>alpha</function></item>\n"
        "<item><function>beta</function></item>\n"
        "</function>"
    )

    _ORDINARY_CALL = (
        "<tool_call>\n"
        "<function=get_weather>\n"
        "<parameter=city>\n"
        "Tokyo\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )

    @pytest.mark.parametrize("chunk_size", [1, 5])
    def test_single_literal_function_end(self, qwen4_request, chunk_size):
        _assert_parse_and_stream(
            qwen4_request,
            self._SINGLE_LITERAL,
            [("run_shell", {"command": self._SINGLE_EXPECTED})],
            chunk_size,
        )

    @pytest.mark.parametrize("chunk_size", [1, 5])
    def test_multiple_literal_function_ends(self, qwen4_request, chunk_size):
        _assert_parse_and_stream(
            qwen4_request,
            self._MULTIPLE_LITERALS,
            [
                (
                    "write_file",
                    {"path": "spec.xml", "content": self._MULTIPLE_EXPECTED},
                )
            ],
            chunk_size,
        )

    @pytest.mark.parametrize("chunk_size", [1, 5])
    def test_consecutive_tool_calls(self, qwen4_request, chunk_size):
        _assert_parse_and_stream(
            qwen4_request,
            self._SINGLE_LITERAL + "\n" + self._ORDINARY_CALL,
            [
                ("run_shell", {"command": self._SINGLE_EXPECTED}),
                ("get_weather", {"city": "Tokyo"}),
            ],
            chunk_size,
        )

    @pytest.mark.parametrize("chunk_size", [1, 5])
    def test_consecutive_tool_calls_without_tool_end(self, qwen4_request, chunk_size):
        first = self._SINGLE_LITERAL.removesuffix(TOOL_CALL_END)
        _assert_parse_and_stream(
            qwen4_request,
            first + self._ORDINARY_CALL,
            [
                ("run_shell", {"command": self._SINGLE_EXPECTED}),
                ("get_weather", {"city": "Tokyo"}),
            ],
            chunk_size,
        )

    @pytest.mark.parametrize("chunk_size", [1, 5])
    def test_ordinary_call_unchanged(self, qwen4_request, chunk_size):
        _assert_parse_and_stream(
            qwen4_request,
            self._ORDINARY_CALL,
            [("get_weather", {"city": "Tokyo"})],
            chunk_size,
        )

    def test_parser_manager_non_streaming_without_token_ids(self):
        parser_cls = ParserManager.get_parser(
            tool_parser_name="qwen4",
            reasoning_parser_name="qwen4",
            enable_auto_tools=True,
        )
        assert parser_cls is not None
        parser = parser_cls(
            make_mock_tokenizer(_VOCAB),
            chat_template_kwargs={"thinking": False},
        )
        request = ChatCompletionRequest(
            model="qwen4",
            messages=[{"role": "user", "content": "hi"}],
            tools=[
                ChatCompletionToolsParam(
                    type="function",
                    function=FunctionDefinition(
                        name="run_shell",
                        parameters={
                            "type": "object",
                            "properties": {"command": {"type": "string"}},
                        },
                    ),
                )
            ],
            tool_choice="auto",
        )
        _, content, tool_calls = parser.parse(
            self._SINGLE_LITERAL,
            request,
            enable_auto_tools=True,
        )
        assert content is None
        assert tool_calls is not None and len(tool_calls) == 1
        assert tool_calls[0].name == "run_shell"
        assert json.loads(tool_calls[0].arguments) == {
            "command": self._SINGLE_EXPECTED,
        }
