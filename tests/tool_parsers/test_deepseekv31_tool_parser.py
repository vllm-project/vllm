# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import regex as re
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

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

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text strictly as ordinary (non-special) token IDs."""
        ids: list[int] = []
        for ch in text:
            if ch not in self._vocab:
                self._vocab[ch] = self._next_id
                self._next_id += 1
            ids.append(self._vocab[ch])
        return ids


def _stream_token_chunks(
    tokenizer: object,
    chunks: list[tuple[str, list[int]]],
    *,
    assert_one_tool_per_delta: bool = False,
) -> tuple[StreamingToolReconstructor, DeepSeekV31ToolParser]:
    parser = DeepSeekV31ToolParser(tokenizer)  # type: ignore[arg-type]
    request = ChatCompletionRequest(
        model="deepseek-v3.1",
        messages=[{"role": "user", "content": "hi"}],
    )
    reconstructor = StreamingToolReconstructor(
        assert_one_tool_per_delta=assert_one_tool_per_delta
    )
    prev_text = ""
    prev_ids: list[int] = []
    for delta_text, delta_ids in chunks:
        curr_text = prev_text + delta_text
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


def _stream_chunks(
    tokenizer: _MockDeepSeekV31Tokenizer,
    chunks: list[str],
    *,
    assert_one_tool_per_delta: bool = False,
) -> tuple[StreamingToolReconstructor, DeepSeekV31ToolParser]:
    token_chunks = [
        (delta_text, tokenizer.encode(delta_text, add_special_tokens=False))
        for delta_text in chunks
    ]
    return _stream_token_chunks(
        tokenizer,
        token_chunks,
        assert_one_tool_per_delta=assert_one_tool_per_delta,
    )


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


@pytest.mark.parametrize("include_sep", [True, False])
def test_streaming_literal_start_token_in_arguments(include_sep: bool):
    """Ordinary tokens spelling tool_call_start_token inside JSON must not split."""
    tokenizer = _MockDeepSeekV31Tokenizer(include_sep=include_sep)
    vocab = tokenizer.get_vocab()
    calls_begin = vocab["<｜tool▁calls▁begin｜>"]
    calls_end = vocab["<｜tool▁calls▁end｜>"]
    call_begin = vocab["<｜tool▁call▁begin｜>"]
    call_end = vocab["<｜tool▁call▁end｜>"]

    expected_args = '{"text":"<｜tool▁call▁begin｜>"}'
    full_output = (
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>"
        f"echo<｜tool▁sep｜>{expected_args}"
        "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
    )
    request = ChatCompletionRequest(
        model="deepseek-v3.1",
        messages=[{"role": "user", "content": "hi"}],
    )
    batch = DeepSeekV31ToolParser(tokenizer).extract_tool_calls(full_output, request)
    assert [(tc.function.name, tc.function.arguments) for tc in batch.tool_calls] == [
        ("echo", expected_args)
    ]

    # Case 1: update path receives literal <｜tool▁call▁begin｜> as ordinary tokens,
    # then closing quote & brace arrive in the same delta as real call_end.
    multi_delta_chunks = [
        (
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>echo<｜tool▁sep｜>",
            tokenizer.encode(
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>echo<｜tool▁sep｜>"
            ),
        ),
        ('{"text":"', tokenizer.encode_ordinary('{"text":"')),
        ("<｜tool▁call▁begin｜>", tokenizer.encode_ordinary("<｜tool▁call▁begin｜>")),
        (
            '"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
            tokenizer.encode_ordinary('"}') + [call_end, calls_end],
        ),
    ]
    # Case 2: literal <｜tool▁call▁begin｜> + closing quote/brace + real end in 1 delta.
    fused_end_chunks = [
        (
            '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>echo<｜tool▁sep｜>{"text":"',
            tokenizer.encode(
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>echo<｜tool▁sep｜>"
            )
            + tokenizer.encode_ordinary('{"text":"'),
        ),
        (
            '<｜tool▁call▁begin｜>"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
            tokenizer.encode_ordinary('<｜tool▁call▁begin｜>"}')
            + [call_end, calls_end],
        ),
    ]
    # Case 3: entire tool call delivered in a single burst.
    single_burst_chunks = [
        (
            full_output,
            [calls_begin, call_begin]
            + tokenizer.encode("echo<｜tool▁sep｜>")
            + tokenizer.encode_ordinary(expected_args)
            + [call_end, calls_end],
        ),
    ]

    for chunks in (multi_delta_chunks, fused_end_chunks, single_burst_chunks):
        reconstructor, parser = _stream_token_chunks(
            tokenizer, chunks, assert_one_tool_per_delta=True
        )
        assert reconstructor.other_content == ""
        assert [
            (tc.function.name, tc.function.arguments) for tc in reconstructor.tool_calls
        ] == [("echo", expected_args)]
        assert json.loads(reconstructor.tool_calls[0].function.arguments) == {
            "text": "<｜tool▁call▁begin｜>"
        }
        assert parser.get_remaining_unstreamed_args() == ""


def test_streaming_literal_end_token_and_delimiters_in_arguments_and_content():
    """Ordinary tokens spelling delimiter strings in args or content stay intact."""
    tokenizer = _MockDeepSeekV31Tokenizer()
    vocab = tokenizer.get_vocab()
    calls_begin = vocab["<｜tool▁calls▁begin｜>"]
    calls_end = vocab["<｜tool▁calls▁end｜>"]
    call_begin = vocab["<｜tool▁call▁begin｜>"]
    call_end = vocab["<｜tool▁call▁end｜>"]

    end_args = '{"text":"<｜tool▁call▁end｜>"}'
    trailing_text = " trailing <｜tool▁call▁end｜> <｜tool▁calls▁end｜>"
    single_tool_chunks = [
        (
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>echo<｜tool▁sep｜>",
            tokenizer.encode(
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>echo<｜tool▁sep｜>"
            ),
        ),
        ('{"text":"', tokenizer.encode_ordinary('{"text":"')),
        ("<｜tool▁call▁end｜>", tokenizer.encode_ordinary("<｜tool▁call▁end｜>")),
        (
            '"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
            tokenizer.encode_ordinary('"}') + [call_end, calls_end],
        ),
        (
            trailing_text,
            tokenizer.encode_ordinary(trailing_text),
        ),
    ]
    reconstructor, parser = _stream_token_chunks(
        tokenizer, single_tool_chunks, assert_one_tool_per_delta=True
    )
    assert reconstructor.other_content == trailing_text
    assert [
        (tc.function.name, tc.function.arguments) for tc in reconstructor.tool_calls
    ] == [("echo", end_args)]
    assert json.loads(reconstructor.tool_calls[0].function.arguments) == {
        "text": "<｜tool▁call▁end｜>"
    }
    assert parser.get_remaining_unstreamed_args() == ""

    # Multi-tool burst where literal <｜tool▁call▁end｜> precedes a real call_end
    # followed by a second tool call containing literal <｜tool▁call▁begin｜> and
    # <｜tool▁calls▁end｜>.
    second_args = '{"text":"<｜tool▁call▁begin｜><｜tool▁calls▁end｜>"}'
    multi_tool_chunks = [
        (
            '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>t0<｜tool▁sep｜>{"text":"',
            [calls_begin, call_begin]
            + tokenizer.encode("t0<｜tool▁sep｜>")
            + tokenizer.encode_ordinary('{"text":"'),
        ),
        (
            (
                '<｜tool▁call▁end｜>"}<｜tool▁call▁end｜>'
                f"<｜tool▁call▁begin｜>t1<｜tool▁sep｜>{second_args}"
                "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
            ),
            tokenizer.encode_ordinary('<｜tool▁call▁end｜>"}')
            + [call_end, call_begin]
            + tokenizer.encode("t1<｜tool▁sep｜>")
            + tokenizer.encode_ordinary(second_args)
            + [call_end, calls_end],
        ),
    ]
    reconstructor, parser = _stream_token_chunks(tokenizer, multi_tool_chunks)
    assert reconstructor.other_content == ""
    assert [
        (tc.function.name, tc.function.arguments) for tc in reconstructor.tool_calls
    ] == [("t0", end_args), ("t1", second_args)]
    assert parser.get_remaining_unstreamed_args() == ""


@pytest.mark.parametrize("include_sep", [True, False])
def test_streaming_two_chunk_split_after_sep(include_sep: bool):
    """Regression test for #48020: first chunk ends right after tool name and sep."""
    tokenizer = _MockDeepSeekV31Tokenizer(include_sep=include_sep)
    chunks = [
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>",
        '{"city": "Paris"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    ]
    reconstructor, parser = _stream_chunks(
        tokenizer, chunks, assert_one_tool_per_delta=True
    )
    assert reconstructor.other_content == ""
    assert [
        (tc.function.name, tc.function.arguments) for tc in reconstructor.tool_calls
    ] == [("get_weather", '{"city": "Paris"}')]
    assert parser.get_remaining_unstreamed_args() == ""


class _ByteLevelDeepSeekV31Tokenizer:
    """Offline HF ByteLevel BPE tokenizer exercising multi-byte UTF-8 DecodeStream."""

    def __init__(self):
        byte_alphabet = pre_tokenizers.ByteLevel.alphabet()
        vocab = {ch: i for i, ch in enumerate(byte_alphabet)}
        self._tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
        self._tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self._tok.decoder = decoders.ByteLevel()
        self._tok.add_special_tokens(
            [
                AddedToken(tok, special=True)
                for tok in _MockDeepSeekV31Tokenizer.SPECIAL_TOKENS
            ]
        )

    def get_vocab(self) -> dict[str, int]:
        return self._tok.get_vocab()

    def encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for ch in text:
            ids.extend(self._tok.encode(ch, add_special_tokens=False).ids)
        return ids

    def decode(
        self,
        ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def stream_decode_chunks(
        self, token_chunks: list[list[int]]
    ) -> list[tuple[str, list[int]]]:
        stream = decoders.DecodeStream(skip_special_tokens=False)
        result: list[tuple[str, list[int]]] = []
        for chunk_ids in token_chunks:
            parts = [
                piece for tid in chunk_ids if (piece := stream.step(self._tok, tid))
            ]
            result.append(("".join(parts), chunk_ids))
        return result


def test_streaming_unicode_and_literal_delimiters_with_byte_level_decode():
    """All token splits of İzmir and literal delimiter payloads match batch mode."""
    tokenizer = _ByteLevelDeepSeekV31Tokenizer()
    vocab = tokenizer.get_vocab()
    calls_begin = vocab["<｜tool▁calls▁begin｜>"]
    calls_end = vocab["<｜tool▁calls▁end｜>"]
    call_begin = vocab["<｜tool▁call▁begin｜>"]
    call_end = vocab["<｜tool▁call▁end｜>"]
    sep = vocab["<｜tool▁sep｜>"]
    request = ChatCompletionRequest(
        model="deepseek-v3.1",
        messages=[{"role": "user", "content": "hi"}],
    )

    # 1. Turkish multi-byte UTF-8 ("İ" = 0xC4 0xB0) split at every token boundary.
    izmir_args = '{"city":"İzmir","options":{"days":3}}'
    izmir_output = (
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>"
        f"get_weather<｜tool▁sep｜>{izmir_args}"
        "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
    )
    izmir_batch = DeepSeekV31ToolParser(tokenizer).extract_tool_calls(  # type: ignore[arg-type]
        izmir_output, request
    )
    expected_izmir = [
        (tc.function.name, tc.function.arguments) for tc in izmir_batch.tool_calls
    ]
    assert expected_izmir == [("get_weather", izmir_args)]

    izmir_ids = (
        [calls_begin, call_begin]
        + tokenizer.encode_ordinary("get_weather")
        + [sep]
        + tokenizer.encode_ordinary(izmir_args)
        + [call_end, calls_end]
    )
    for split in range(1, len(izmir_ids)):
        chunks = tokenizer.stream_decode_chunks([izmir_ids[:split], izmir_ids[split:]])
        reconstructor, parser = _stream_token_chunks(
            tokenizer, chunks, assert_one_tool_per_delta=True
        )
        assert [
            (tc.function.name, tc.function.arguments) for tc in reconstructor.tool_calls
        ] == expected_izmir
        assert parser.get_remaining_unstreamed_args() == ""

    # 2. Byte-level replay of literal <｜tool▁call▁begin｜> and <｜tool▁call▁end｜>.
    for literal_args in (
        '{"text":"<｜tool▁call▁begin｜>"}',
        '{"text":"<｜tool▁call▁end｜>"}',
    ):
        token_ids = (
            [calls_begin, call_begin]
            + tokenizer.encode_ordinary("echo")
            + [sep]
            + tokenizer.encode_ordinary(literal_args)
            + [call_end, calls_end]
        )
        for split in range(1, len(token_ids)):
            chunks = tokenizer.stream_decode_chunks(
                [token_ids[:split], token_ids[split:]]
            )
            reconstructor, parser = _stream_token_chunks(
                tokenizer, chunks, assert_one_tool_per_delta=True
            )
            assert [
                (tc.function.name, tc.function.arguments)
                for tc in reconstructor.tool_calls
            ] == [("echo", literal_args)]
            assert parser.get_remaining_unstreamed_args() == ""
