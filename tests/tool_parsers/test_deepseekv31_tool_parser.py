# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import regex as re

from tests.tool_parsers.utils import (
    StreamingToolReconstructor,
    run_tool_extraction,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.tokenizers import get_tokenizer
from vllm.tool_parsers.deepseekv31_tool_parser import (
    DeepSeekV31ToolParser,
)

MODEL = "deepseek-ai/DeepSeek-V3.1"


@pytest.fixture(scope="module")
def deepseekv31_tokenizer():
    return get_tokenizer(tokenizer_name=MODEL)


@pytest.fixture
def parser(deepseekv31_tokenizer):
    return DeepSeekV31ToolParser(deepseekv31_tokenizer)


def test_extract_tool_calls_with_tool(parser):
    model_output = (
        "normal text"
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>foo<｜tool▁sep｜>{"x":1}<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>"
    )
    result = parser.extract_tool_calls(model_output, None)
    assert result.tools_called
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].function.name == "foo"
    assert result.tool_calls[0].function.arguments == '{"x":1}'
    assert result.content == "normal text"


def test_extract_tool_calls_with_multiple_tools(parser):
    model_output = (
        "some prefix text"
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>foo<｜tool▁sep｜>{"x":1}<｜tool▁call▁end｜>'
        '<｜tool▁call▁begin｜>bar<｜tool▁sep｜>{"y":2}<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>"
        " some suffix text"
    )

    result = parser.extract_tool_calls(model_output, None)

    assert result.tools_called
    assert len(result.tool_calls) == 2

    assert result.tool_calls[0].function.name == "foo"
    assert result.tool_calls[0].function.arguments == '{"x":1}'

    assert result.tool_calls[1].function.name == "bar"
    assert result.tool_calls[1].function.arguments == '{"y":2}'

    # prefix is content
    assert result.content == "some prefix text"


@pytest.mark.parametrize("streaming", [True, False])
def test_extract_tool_calls_with_multiline_arguments(parser, streaming):
    # The model may pretty-print the JSON arguments over several lines.
    args = {"x": 1, "y": [1, 2]}
    model_output = (
        "<｜tool▁calls▁begin｜>"
        f"<｜tool▁call▁begin｜>foo<｜tool▁sep｜>{json.dumps(args, indent=2)}"
        "<｜tool▁call▁end｜>"
        '<｜tool▁call▁begin｜>bar<｜tool▁sep｜>{"y":2}<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>"
    )

    _, tool_calls = run_tool_extraction(parser, model_output, streaming=streaming)

    assert [call.function.name for call in tool_calls] == ["foo", "bar"]
    assert json.loads(tool_calls[0].function.arguments) == args
    assert json.loads(tool_calls[1].function.arguments) == {"y": 2}


class _MockDeepSeekV31Tokenizer:
    """Lightweight tokenizer mirroring DeepSeek-V3.1 special tool tokens."""

    SPECIAL_TOKENS = (
        "<｜tool▁calls▁begin｜>",
        "<｜tool▁calls▁end｜>",
        "<｜tool▁call▁begin｜>",
        "<｜tool▁call▁end｜>",
        "<｜tool▁sep｜>",
    )

    def __init__(self, include_sep: bool = True):
        specials = self.SPECIAL_TOKENS if include_sep else self.SPECIAL_TOKENS[:-1]
        self._vocab = {tok: 128806 + i for i, tok in enumerate(specials)}
        self._next_id = 1000
        self._pattern = re.compile(
            "|".join(re.escape(tok) for tok in specials)
            + r"|[A-Za-z_]+|[0-9]+|\s+|[\s\S]"
        )

    def get_vocab(self) -> dict[str, int]:
        return self._vocab

    def tokenize(self, text: str) -> list[str]:
        pieces = self._pattern.findall(text)
        for piece in pieces:
            if piece not in self._vocab:
                self._vocab[piece] = self._next_id
                self._next_id += 1
        return pieces

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self._vocab[piece] for piece in self.tokenize(text)]


def _stream_chunks(
    tokenizer: _MockDeepSeekV31Tokenizer,
    chunks: list[str],
    *,
    assert_one_tool_per_delta: bool = False,
) -> tuple[StreamingToolReconstructor, DeepSeekV31ToolParser]:
    parser = DeepSeekV31ToolParser(tokenizer)
    request = ChatCompletionRequest(
        model="deepseek-v3.1",
        messages=[{"role": "user", "content": "hi"}],
    )
    reconstructor = StreamingToolReconstructor(
        assert_one_tool_per_delta=assert_one_tool_per_delta
    )
    prev_text = ""
    prev_ids: list[int] = []
    for delta_text in chunks:
        curr_text = prev_text + delta_text
        delta_ids = tokenizer.encode(delta_text, add_special_tokens=False)
        curr_ids = prev_ids + delta_ids
        delta = parser.extract_tool_calls_streaming(
            prev_text,
            curr_text,
            delta_text,
            prev_ids,
            curr_ids,
            delta_ids,
            request,
        )
        if delta is not None:
            reconstructor.append_delta(delta)
        prev_text, prev_ids = curr_text, curr_ids
    return reconstructor, parser


@pytest.mark.parametrize("include_sep", [True, False])
def test_streaming_fused_closing_brace_reproducer(include_sep: bool):
    """Regression test for #74093: closing '}' fused with end delimiters."""
    tokenizer = _MockDeepSeekV31Tokenizer(include_sep=include_sep)
    chunks = [
        (
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>"
            'get_weather<｜tool▁sep｜>{"city": "Tokyo'
        ),
        '"',
        "}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    ]
    reconstructor, parser = _stream_chunks(
        tokenizer, chunks, assert_one_tool_per_delta=True
    )

    assert reconstructor.other_content == ""
    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function.name == "get_weather"
    assert reconstructor.tool_calls[0].function.arguments == '{"city": "Tokyo"}'
    assert json.loads(reconstructor.tool_calls[0].function.arguments) == {
        "city": "Tokyo"
    }
    assert parser.streamed_args_for_tool == ['{"city": "Tokyo"}']
    assert parser.get_remaining_unstreamed_args() == ""


_BURST_INVARIANCE_CASES = [
    pytest.param(
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"city": "Tokyo"}'
        "<｜tool▁call▁end｜>"
        "<｜tool▁calls▁end｜>",
        id="single_tool_call",
    ),
    pytest.param(
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"city": "Tokyo"}'
        "<｜tool▁call▁end｜>"
        "<｜tool▁call▁begin｜>search_hotels<｜tool▁sep｜>"
        '{"location": "Tokyo", "nights": 3}'
        "<｜tool▁call▁end｜>"
        "<｜tool▁calls▁end｜>",
        id="multiple_tool_calls",
    ),
    pytest.param(
        "Let me check that for you."
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"city": "Paris"}'
        "<｜tool▁call▁end｜>"
        "<｜tool▁calls▁end｜>",
        id="prefix_content_and_tool",
    ),
    pytest.param(
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>compute<｜tool▁sep｜>{"a": {"b": 1}, "ok": true}'
        "<｜tool▁call▁end｜>"
        "<｜tool▁calls▁end｜>",
        id="nested_json_arguments",
    ),
    pytest.param(
        "<｜tool▁calls▁begin｜>"
        "<｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{}"
        "<｜tool▁call▁end｜>"
        "<｜tool▁calls▁end｜>",
        id="empty_json_object_arguments",
    ),
    pytest.param(
        "<｜tool▁calls▁begin｜>"
        "<｜tool▁call▁begin｜>ping<｜tool▁sep｜><｜tool▁call▁end｜>"
        '<｜tool▁call▁begin｜>foo<｜tool▁sep｜>{"x": 1}<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>",
        id="empty_arguments_then_second_tool",
    ),
    pytest.param(
        "<｜tool▁calls▁begin｜>"
        "<｜tool▁call▁begin｜>foo<｜tool▁sep｜>"
        + json.dumps({"x": 1, "y": [1, 2]}, indent=2)
        + "<｜tool▁call▁end｜>"
        '<｜tool▁call▁begin｜>bar<｜tool▁sep｜>{"y": 2}<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>",
        id="multiline_json_arguments",
    ),
    pytest.param(
        "Here is a plain text response with no tool calls.",
        id="plain_text_no_tools",
    ),
]


@pytest.mark.parametrize("model_output", _BURST_INVARIANCE_CASES)
@pytest.mark.parametrize("burst_size", [2, 3, 4, 5])
def test_streaming_multi_token_bursts_match_batch(
    model_output: str,
    burst_size: int,
):
    """Streaming under k-token MTP bursts at every offset matches batch mode."""
    tokenizer = _MockDeepSeekV31Tokenizer()
    request = ChatCompletionRequest(
        model="deepseek-v3.1",
        messages=[{"role": "user", "content": "hi"}],
    )
    batch = DeepSeekV31ToolParser(tokenizer).extract_tool_calls(model_output, request)
    expected_content = batch.content or ""
    expected_tools = [
        (tc.function.name, tc.function.arguments) for tc in batch.tool_calls
    ]

    pieces = tokenizer.tokenize(model_output)
    for offset in range(min(burst_size, len(pieces))):
        chunks = []
        if offset > 0:
            chunks.append("".join(pieces[:offset]))
        for start in range(offset, len(pieces), burst_size):
            chunks.append("".join(pieces[start : start + burst_size]))

        reconstructor, parser = _stream_chunks(
            tokenizer,
            chunks,
            assert_one_tool_per_delta=len(expected_tools) <= 1,
        )
        got_tools = [
            (tc.function.name, tc.function.arguments) for tc in reconstructor.tool_calls
        ]
        assert reconstructor.other_content == expected_content
        assert got_tools == expected_tools
        assert len({tc.id for tc in reconstructor.tool_calls}) == len(expected_tools)
        assert parser.streamed_args_for_tool == [args for _, args in expected_tools]
        assert len(parser.prev_tool_call_arr) == len(expected_tools)
        assert parser.get_remaining_unstreamed_args() == ""


def test_streaming_multiple_tools_fused_in_single_burst():
    """Back-to-back tool calls fused in one burst keep clean indices and args."""
    tokenizer = _MockDeepSeekV31Tokenizer()

    # Entire multi-tool block delivered in a single burst.
    full_burst = (
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>foo<｜tool▁sep｜>{"x": 1}<｜tool▁call▁end｜>'
        '<｜tool▁call▁begin｜>bar<｜tool▁sep｜>{"y": 2}<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>"
    )
    reconstructor, parser = _stream_chunks(tokenizer, [full_burst])
    assert reconstructor.other_content == ""
    assert [
        (tc.function.name, tc.function.arguments) for tc in reconstructor.tool_calls
    ] == [("foo", '{"x": 1}'), ("bar", '{"y": 2}')]
    assert reconstructor.tool_calls[0].id != reconstructor.tool_calls[1].id
    assert parser.get_remaining_unstreamed_args() == ""

    # Single burst closing tool 0, running complete tool 1, and opening tool 2.
    spanning_chunks = [
        '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>t0<｜tool▁sep｜>{"a": 1',
        (
            "}<｜tool▁call▁end｜>"
            '<｜tool▁call▁begin｜>t1<｜tool▁sep｜>{"b": {"c": 2}}<｜tool▁call▁end｜>'
            '<｜tool▁call▁begin｜>t2<｜tool▁sep｜>{"d": '
        ),
        "true}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    ]
    reconstructor, parser = _stream_chunks(tokenizer, spanning_chunks)
    assert [
        (tc.function.name, json.loads(tc.function.arguments))
        for tc in reconstructor.tool_calls
    ] == [
        ("t0", {"a": 1}),
        ("t1", {"b": {"c": 2}}),
        ("t2", {"d": True}),
    ]
    assert len({tc.id for tc in reconstructor.tool_calls}) == 3
    assert parser.get_remaining_unstreamed_args() == ""


def test_streaming_content_and_tool_call_fused_in_single_burst():
    """Prefix text and a complete tool call fused in one burst emit both."""
    tokenizer = _MockDeepSeekV31Tokenizer()
    request = ChatCompletionRequest(
        model="deepseek-v3.1",
        messages=[{"role": "user", "content": "hi"}],
    )
    model_output = (
        "Sure, checking weather."
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"city": "Tokyo"}'
        "<｜tool▁call▁end｜>"
        "<｜tool▁calls▁end｜>"
    )

    parser = DeepSeekV31ToolParser(tokenizer)
    token_ids = tokenizer.encode(model_output, add_special_tokens=False)
    delta = parser.extract_tool_calls_streaming(
        "", model_output, model_output, [], token_ids, token_ids, request
    )
    assert delta is not None
    assert delta.content == "Sure, checking weather."
    assert len(delta.tool_calls) == 1
    tc = delta.tool_calls[0]
    assert tc.index == 0
    assert tc.id is not None
    assert tc.type == "function"
    assert tc.function is not None
    assert tc.function.name == "get_weather"
    assert tc.function.arguments == '{"city": "Tokyo"}'

    batch = DeepSeekV31ToolParser(tokenizer).extract_tool_calls(model_output, request)
    assert delta.content == batch.content
    assert tc.function.name == batch.tool_calls[0].function.name
    assert tc.function.arguments == batch.tool_calls[0].function.arguments


@pytest.mark.parametrize(
    ("chunks", "expected_args"),
    [
        (
            [
                (
                    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>"
                    'f<｜tool▁sep｜>{"a": {"b": 1'
                ),
                "}}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            ],
            {"a": {"b": 1}},
        ),
        (
            [
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>f<｜tool▁sep｜>{",
                "}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            ],
            {},
        ),
        (
            [
                '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>f<｜tool▁sep｜>{"ok": ',
                "true}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            ],
            {"ok": True},
        ),
    ],
)
def test_streaming_non_quote_closing_tokens_fused_with_end_tag(
    chunks: list[str],
    expected_args: dict,
):
    """Fused closing tokens without a preceding quote (}}, }, true}) are preserved."""
    tokenizer = _MockDeepSeekV31Tokenizer()
    reconstructor, parser = _stream_chunks(
        tokenizer, chunks, assert_one_tool_per_delta=True
    )
    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function.name == "f"
    assert json.loads(reconstructor.tool_calls[0].function.arguments) == expected_args
    assert parser.get_remaining_unstreamed_args() == ""
