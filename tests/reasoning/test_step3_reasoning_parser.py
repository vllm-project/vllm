# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import cast

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.step3_reasoning_parser import Step3ReasoningParser
from vllm.tokenizers import TokenizerLike, get_tokenizer

pytestmark = pytest.mark.skip_global_cleanup

REASONING_MODEL_NAME = "stepfun-ai/step3"


class _FakeStep3Tokenizer:
    """Minimal offline tokenizer for Step3 streaming/non-streaming unit tests."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<think>": 1, "</think>": 2}
        self._id_to_tok: dict[int, str] = {1: "<think>", 2: "</think>"}
        self._next_id = 3

    def get_vocab(self) -> dict[str, int]:
        return self._vocab

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("</think>", i):
                ids.append(2)
                i += len("</think>")
            elif text.startswith("<think>", i):
                ids.append(1)
                i += len("<think>")
            else:
                ch = text[i]
                tid = self._vocab.get(ch)
                if tid is None:
                    tid = self._next_id
                    self._next_id += 1
                    self._vocab[ch] = tid
                    self._id_to_tok[tid] = ch
                ids.append(tid)
                i += 1
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self._id_to_tok[tid] for tid in ids)


def _stream_chunks(
    parser: Step3ReasoningParser,
    tokenizer: _FakeStep3Tokenizer,
    chunks: list[str],
) -> tuple[str | None, str | None]:
    prev_text = ""
    prev_ids: list[int] = []
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    end_id = parser.think_end_token_id
    for delta_text in chunks:
        delta_ids = tokenizer.encode(delta_text)
        curr_text = prev_text + delta_text
        curr_ids = prev_ids + delta_ids
        had_end = end_id in prev_ids
        has_end_in_delta = end_id in delta_ids
        expected_ended = had_end or has_end_in_delta

        # End-detection methods must agree with extraction on the same inputs,
        # and is_reasoning_end_streaming must depend only on delta_ids (O(1)).
        assert parser.is_reasoning_end(curr_ids) is expected_ended
        assert parser.is_reasoning_end_streaming(curr_ids, delta_ids) is (
            has_end_in_delta
        )
        assert parser.is_reasoning_end_streaming([], delta_ids) is has_end_in_delta

        delta = parser.extract_reasoning_streaming(
            prev_text, curr_text, delta_text, prev_ids, curr_ids, delta_ids
        )
        if delta is not None:
            if not expected_ended:
                assert delta.content is None
            elif had_end:
                assert delta.reasoning is None
            if delta.reasoning:
                reasoning_parts.append(delta.reasoning)
            if delta.content:
                content_parts.append(delta.content)
        prev_text = curr_text
        prev_ids = curr_ids
    return "".join(reasoning_parts) or None, "".join(content_parts) or None


@pytest.fixture(scope="module")
def step3_parser():
    tokenizer = get_tokenizer(tokenizer_name=REASONING_MODEL_NAME)
    return ReasoningParserManager.get_reasoning_parser("step3")(tokenizer)


def test_count_reasoning_tokens_stops_at_think_end(step3_parser):
    end = step3_parser.think_end_token_id
    assert step3_parser.count_reasoning_tokens([11, 12, end, 13]) == 2


def test_count_reasoning_tokens_without_think_end(step3_parser):
    """Step3 treats output as reasoning until </think> appears."""
    assert step3_parser.count_reasoning_tokens([11, 12, 13]) == 3


def test_streaming_preserves_single_end_token_after_reasoning():
    """A literal </think> token after reasoning ends stays in content."""
    tok = _FakeStep3Tokenizer()
    parser = Step3ReasoningParser(cast(TokenizerLike, tok))
    prev_text = "thought</think>answer "
    prev_ids = tok.encode(prev_text)
    delta_text = "</think>"
    delta_ids = tok.encode(delta_text)

    delta = parser.extract_reasoning_streaming(
        prev_text,
        prev_text + delta_text,
        delta_text,
        prev_ids,
        prev_ids + delta_ids,
        delta_ids,
    )
    assert delta is not None
    assert delta.reasoning is None
    assert delta.content == "</think>"


def test_streaming_preserves_multi_token_end_tag_after_reasoning():
    """Multi-token deltas containing </think> after reasoning ends stay in content."""
    tok = _FakeStep3Tokenizer()
    parser = Step3ReasoningParser(cast(TokenizerLike, tok))
    prev_text = "thought</think>see "
    prev_ids = tok.encode(prev_text)
    delta_text = "tag </think> ok"
    delta_ids = tok.encode(delta_text)

    delta = parser.extract_reasoning_streaming(
        prev_text,
        prev_text + delta_text,
        delta_text,
        prev_ids,
        prev_ids + delta_ids,
        delta_ids,
    )
    assert delta is not None
    assert delta.reasoning is None
    assert delta.content == "tag </think> ok"


@pytest.mark.parametrize(
    ("delta_text", "expected_reasoning", "expected_content"),
    [
        ("end</think>a</think>b", "end", "a</think>b"),
        ("</think>ans", None, "ans"),
        ("end</think>", "end", None),
        ("</think></think>", None, "</think>"),
    ],
)
def test_streaming_first_end_token_split_in_multi_token_delta(
    delta_text: str,
    expected_reasoning: str | None,
    expected_content: str | None,
):
    """First </think> in a multi-token delta ends reasoning; trailing ones stay."""
    tok = _FakeStep3Tokenizer()
    parser = Step3ReasoningParser(cast(TokenizerLike, tok))
    delta_ids = tok.encode(delta_text)

    delta = parser.extract_reasoning_streaming(
        "", delta_text, delta_text, [], delta_ids, delta_ids
    )
    assert parser.is_reasoning_end(delta_ids) is True
    assert parser.is_reasoning_end_streaming(delta_ids, delta_ids) is True
    # Backwards single-token scan (as in StructuredOutputManager) lands on the
    # first </think>, matching where extract_reasoning_streaming splits.
    constraint_start = len(delta_ids) + 1
    for i in range(len(delta_ids), 0, -1):
        if parser.is_reasoning_end_streaming(delta_ids[:i], (delta_ids[i - 1],)):
            constraint_start = i
    assert constraint_start == delta_ids.index(parser.think_end_token_id) + 1
    assert delta is not None
    assert delta.reasoning == expected_reasoning
    assert delta.content == expected_content


def test_streaming_multi_token_end_only_delta_returns_none():
    """A multi-token delta decoding solely to </think> returns None."""
    tok = _FakeStep3Tokenizer()
    parser = Step3ReasoningParser(cast(TokenizerLike, tok))
    # Simulate </think> paired with a stripped special token (e.g. EOS).
    delta_ids = [parser.think_end_token_id, 999]
    delta = parser.extract_reasoning_streaming(
        "", "</think>", "</think>", [], delta_ids, delta_ids
    )
    assert parser.is_reasoning_end(delta_ids) is True
    assert parser.is_reasoning_end_streaming(delta_ids, delta_ids) is True
    assert delta is None


@pytest.mark.parametrize(
    ("chunks", "expected_streaming", "expected_non_streaming"),
    [
        (
            ["thought", "</think>", "mid", "</think>", "end"],
            ("thought", "mid</think>end"),
            ("thought", "mid</think>end"),
        ),
        (
            ["thought", "</think>", "tag </think> ok"],
            ("thought", "tag </think> ok"),
            ("thought", "tag </think> ok"),
        ),
        (
            ["thought</think>a</think>b", " tail"],
            ("thought", "a</think>b tail"),
            ("thought", "a</think>b tail"),
        ),
        (
            ["</think>", "ans", "</think>"],
            (None, "ans</think>"),
            ("", "ans</think>"),
        ),
        (
            ["still thinking", " no end"],
            ("still thinking no end", None),
            ("still thinking no end", None),
        ),
    ],
)
def test_streaming_matches_non_streaming(
    chunks: list[str],
    expected_streaming: tuple[str | None, str | None],
    expected_non_streaming: tuple[str | None, str | None],
):
    """Streaming reconstruction and end-detection match non-streaming."""
    tok = _FakeStep3Tokenizer()
    parser = Step3ReasoningParser(cast(TokenizerLike, tok))
    full_text = "".join(chunks)
    req = ChatCompletionRequest(
        model="step3", messages=[{"role": "user", "content": "hi"}]
    )

    ns_result = parser.extract_reasoning(full_text, req)
    st_result = _stream_chunks(parser, tok, chunks)
    assert st_result == expected_streaming
    assert ns_result == expected_non_streaming
