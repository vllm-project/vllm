# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import cast

import pytest

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.kimi_k3 import KimiK3Parser
from vllm.parser.parser_manager import ParserManager
from vllm.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser
from vllm.tokenizers import TokenizerLike

pytestmark = pytest.mark.skip_global_cleanup

OPEN = "<|open|>"
CLOSE = "<|close|>"
SEP = "<|sep|>"
THINK_OPEN = f"{OPEN}think{SEP}"
THINK_CLOSE = f"{CLOSE}think{SEP}"
RESPONSE_OPEN = f"{OPEN}response{SEP}"
OPEN_IDS = [1, 2, 3]
CLOSE_IDS = [4, 2, 3]
RESPONSE_OPEN_IDS = [ord(ch) for ch in RESPONSE_OPEN]


class DummyTokenizer:
    def __len__(self) -> int:
        return 1

    def get_vocab(self) -> dict[str, int]:
        return {}

    def encode(self, text: str, *args, **kwargs) -> list[int]:
        if text == THINK_OPEN:
            return [1, 2, 3]
        if text == THINK_CLOSE:
            return [4, 2, 3]
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int], *args, **kwargs) -> str:
        pieces = {1: OPEN, 2: "think", 3: SEP, 4: CLOSE, 5: "response"}
        return "".join(pieces.get(i) or chr(i) for i in ids)


def _dummy_tokenizer() -> TokenizerLike:
    return cast(TokenizerLike, DummyTokenizer())


class ReasoningOnlyParser(KimiK3Parser):
    reasoning_parser_cls = KimiK3ReasoningParser


def test_parser_manager_selects_kimi_k3_parser_for_reasoning_only():
    parser_cls = ParserManager.get_parser(reasoning_parser_name="kimi_k3")

    assert parser_cls is not None
    assert issubclass(parser_cls, KimiK3Parser)
    assert parser_cls.reasoning_parser_cls is KimiK3ReasoningParser
    assert parser_cls.tool_parser_cls is None


def test_parser_selection_thinking_disabled():
    parser = KimiK3ReasoningParser(
        DummyTokenizer(), chat_template_kwargs={"thinking": False}
    )

    assert parser._thinking_enabled is False


def test_extract_reasoning_with_xtml_tags():
    parser = KimiK3ReasoningParser(DummyTokenizer())
    request = ChatCompletionRequest(model="test-model", messages=[])

    reasoning, content = parser.extract_reasoning_content(
        f"{THINK_OPEN}step{THINK_CLOSE}{RESPONSE_OPEN}answer",
        request,
    )

    assert reasoning == "step"
    assert content == "answer"


def test_extract_reasoning_with_generation_prefix_consumed():
    parser = KimiK3ReasoningParser(DummyTokenizer())
    request = ChatCompletionRequest(model="test-model", messages=[])

    reasoning, content = parser.extract_reasoning_content(
        f"step{THINK_CLOSE}{RESPONSE_OPEN}answer",
        request,
    )

    assert reasoning == "step"
    assert content == "answer"


def test_delegating_parser_strips_response_wrapper_without_tool_parser():
    parser = ReasoningOnlyParser(_dummy_tokenizer())
    request = ChatCompletionRequest(model="test-model", messages=[])

    reasoning, content, tool_calls = parser.parse(
        f"{THINK_OPEN}step{THINK_CLOSE}{RESPONSE_OPEN}answer",
        request,
    )

    assert reasoning == "step"
    assert content == "answer"
    assert tool_calls == []


def test_is_reasoning_end_uses_full_input_ids():
    parser = KimiK3ReasoningParser(DummyTokenizer())

    assert not parser.is_reasoning_end([4, 2])
    assert parser.is_reasoning_end([4, 2, 3])


def test_is_reasoning_end_ignores_stale_close_from_prior_turn():
    # DummyTokenizer: THINK_OPEN -> [1, 2, 3], THINK_CLOSE -> [4, 2, 3].
    # Multi-turn / agent continuation: a prior turn's think channel (its close
    # marker) is kept in the prompt, then the current turn opens a new think
    # block that has not closed yet. Reasoning must read as NOT ended, otherwise
    # the structured-output gate constrains the current turn's reasoning.
    parser = KimiK3ReasoningParser(DummyTokenizer())

    stale_close = [4, 2, 3]
    new_open = [1, 2, 3]
    # prior close, then current-turn open still unclosed -> not ended
    assert not parser.is_reasoning_end([*stale_close, *new_open])
    # ...then the current turn emits its own close -> ended
    assert parser.is_reasoning_end([*stale_close, *new_open, *stale_close])
    # open with no close yet -> not ended
    assert not parser.is_reasoning_end([*new_open])


@pytest.mark.parametrize(
    ("token_ids", "expected"),
    [
        pytest.param(
            [*OPEN_IDS, 9, 10, *CLOSE_IDS, *RESPONSE_OPEN_IDS, 11],
            2,
            id="open_and_close_markers",
        ),
        pytest.param(
            [9, 10, *CLOSE_IDS, *RESPONSE_OPEN_IDS, 11],
            2,
            id="open_marker_consumed_as_generation_prefix",
        ),
        pytest.param([*RESPONSE_OPEN_IDS, 11, 12], 0, id="response_only"),
        pytest.param([*OPEN_IDS, 9, 10], 2, id="unterminated_after_open"),
        pytest.param([9, 10, 11], 3, id="unterminated_without_markers"),
        pytest.param([], 0, id="empty"),
        pytest.param([9, 4, 2, 10], 4, id="partial_close_marker_is_reasoning"),
        pytest.param(
            [*OPEN_IDS, 9, *RESPONSE_OPEN_IDS, 11],
            1,
            id="response_open_inside_open_think_ends_reasoning",
        ),
    ],
)
def test_count_reasoning_tokens_matches_think_channel(token_ids, expected):
    """reasoning_tokens must cover exactly what extract_reasoning labels as
    reasoning: marker tokens are excluded and a consumed generation prefix
    means the output starts inside the think channel."""
    parser = KimiK3ReasoningParser(DummyTokenizer())

    assert parser.count_reasoning_tokens(token_ids) == expected


def test_count_reasoning_tokens_is_zero_when_thinking_disabled():
    parser = KimiK3ReasoningParser(
        DummyTokenizer(), chat_template_kwargs={"thinking": False}
    )

    assert parser.count_reasoning_tokens([*OPEN_IDS, 9, 10, *CLOSE_IDS]) == 0


def test_count_reasoning_tokens_through_delegating_parser():
    parser = ReasoningOnlyParser(_dummy_tokenizer())

    assert parser.count_reasoning_tokens([*OPEN_IDS, 9, *CLOSE_IDS, 11]) == 1


def test_streaming_split_open_marker_is_held_back():
    parser = KimiK3ReasoningParser(DummyTokenizer())

    first = parser.extract_reasoning_content_streaming(
        previous_text="",
        current_text=OPEN,
        delta_text=OPEN,
        previous_token_ids=[],
        current_token_ids=[1],
        delta_token_ids=[1],
    )
    second = parser.extract_reasoning_content_streaming(
        previous_text=OPEN,
        current_text=f"{OPEN}think",
        delta_text="think",
        previous_token_ids=[1],
        current_token_ids=[1, 2],
        delta_token_ids=[2],
    )
    third = parser.extract_reasoning_content_streaming(
        previous_text=f"{OPEN}think",
        current_text=THINK_OPEN + "step",
        delta_text=f"{SEP}step",
        previous_token_ids=[1, 2],
        current_token_ids=[1, 2, 3, 9],
        delta_token_ids=[3, 9],
    )

    assert first is None
    assert second is None
    assert isinstance(third, DeltaMessage)
    assert third.reasoning == "step"


def test_streaming_split_close_marker_hands_content_downstream():
    parser = KimiK3ReasoningParser(DummyTokenizer())

    previous_text = f"{THINK_OPEN}step"
    partial_close = parser.extract_reasoning_content_streaming(
        previous_text=previous_text,
        current_text=previous_text + CLOSE,
        delta_text=CLOSE,
        previous_token_ids=[1, 2, 3, 9],
        current_token_ids=[1, 2, 3, 9, 4],
        delta_token_ids=[4],
    )
    closed = parser.extract_reasoning_content_streaming(
        previous_text=previous_text + CLOSE,
        current_text=previous_text + f"{THINK_CLOSE}{RESPONSE_OPEN}answer",
        delta_text=f"think{SEP}{RESPONSE_OPEN}answer",
        previous_token_ids=[1, 2, 3, 9, 4],
        current_token_ids=[1, 2, 3, 9, 4, 2, 3, 10],
        delta_token_ids=[2, 3, 10],
    )

    assert partial_close is None
    assert isinstance(closed, DeltaMessage)
    assert closed.reasoning is None
    assert closed.content == f"{RESPONSE_OPEN}answer"
    assert parser.extract_content_ids([2, 3, 10]) == [10]


def test_thinking_disabled_streams_content():
    parser = KimiK3ReasoningParser(
        DummyTokenizer(), chat_template_kwargs={"enable_thinking": False}
    )

    delta = parser.extract_reasoning_content_streaming(
        previous_text="",
        current_text=f"{RESPONSE_OPEN}answer",
        delta_text=f"{RESPONSE_OPEN}answer",
        previous_token_ids=[],
        current_token_ids=[1],
        delta_token_ids=[1],
    )

    assert isinstance(delta, DeltaMessage)
    assert delta.content == f"{RESPONSE_OPEN}answer"
    assert delta.reasoning is None


def test_delegating_parser_thinking_false_streams_response_content():
    parser = ReasoningOnlyParser(
        _dummy_tokenizer(),
        chat_template_kwargs={"thinking": False},
    )
    request = ChatCompletionRequest(
        model="test-model",
        messages=[],
        chat_template_kwargs={"thinking": False},
    )

    first = parser.parse_delta(
        delta_text="OK",
        delta_token_ids=[10],
        request=request,
        prompt_token_ids=[1],
        finished=False,
    )
    partial_close = parser.parse_delta(
        delta_text=CLOSE,
        delta_token_ids=[2],
        request=request,
        prompt_token_ids=[1],
        finished=False,
    )
    closed = parser.parse_delta(
        delta_text=f"response{SEP}",
        delta_token_ids=[3, 4],
        request=request,
        prompt_token_ids=[1],
        finished=False,
    )

    assert first is not None
    assert first.content == "OK"
    assert first.reasoning is None
    assert partial_close is None
    assert closed is None


@pytest.mark.parametrize(
    "req",
    [
        ChatCompletionRequest(model="test-model", messages=[]),
        ResponsesRequest(model="test-model", input="hi"),
    ],
)
def test_adjust_request_keeps_xtml_markers_contiguous(req):
    parser = KimiK3ReasoningParser(DummyTokenizer())

    adjusted = parser.adjust_request(req)

    assert adjusted.skip_special_tokens is False
    assert adjusted.spaces_between_special_tokens is False


def _reference_is_reasoning_end(input_ids: list[int]) -> bool:
    """Full-sequence reference for the streaming check to be measured against.

    Two independent last-occurrence scans, i.e. the straightforward reading of
    "reasoning ended iff the newest think marker is a close marker".
    """

    def last(needle: list[int]) -> int:
        for i in range(len(input_ids) - len(needle), -1, -1):
            if input_ids[i : i + len(needle)] == needle:
                return i
        return -1

    last_close, last_open = last(CLOSE_IDS), last(OPEN_IDS)
    if last_open == -1:
        return last_close != -1
    return last_close > last_open


def test_is_reasoning_end_streaming_only_scans_the_step_window():
    """The decode-step check must not re-derive the answer from the whole
    sequence: an already-closed think block earlier in the sequence is the
    engine's business (it latches `reasoning_ended`), not this call's."""
    parser = KimiK3ReasoningParser(DummyTokenizer())
    prompt = [*CLOSE_IDS, *OPEN_IDS, 9, 9, 9]

    assert not parser.is_reasoning_end_streaming([*prompt, 7], [7])
    assert parser.is_reasoning_end_streaming([*prompt, *CLOSE_IDS], CLOSE_IDS)


def test_is_reasoning_end_streaming_detects_marker_across_step_boundary():
    """A 3-token marker can be split over decode steps; the check carries the
    preceding len(marker)-1 tokens so the final token still completes it."""
    parser = KimiK3ReasoningParser(DummyTokenizer())
    history = [*OPEN_IDS, 5, *CLOSE_IDS[:2]]

    assert not parser.is_reasoning_end_streaming(history, [CLOSE_IDS[1]])
    assert parser.is_reasoning_end_streaming([*history, CLOSE_IDS[2]], [CLOSE_IDS[2]])


def test_is_reasoning_end_streaming_reopened_block_is_not_ended():
    """Kimi K3 may close and immediately reopen the think channel inside one
    window (speculative decoding lands several tokens per step). The newest
    marker wins, matching is_reasoning_end."""
    parser = KimiK3ReasoningParser(DummyTokenizer())
    window = [*CLOSE_IDS, *OPEN_IDS]

    assert not parser.is_reasoning_end_streaming([*OPEN_IDS, 5, *window], window)


def test_is_reasoning_end_streaming_accepts_an_iterator_delta():
    """`should_advance` may hand over an islice rather than a list."""
    parser = KimiK3ReasoningParser(DummyTokenizer())
    full = [*OPEN_IDS, 5, *CLOSE_IDS]

    assert parser.is_reasoning_end_streaming(full, iter(CLOSE_IDS))


def test_is_reasoning_end_streaming_thinking_disabled():
    parser = KimiK3ReasoningParser(
        DummyTokenizer(), chat_template_kwargs={"thinking": False}
    )

    assert parser.is_reasoning_end_streaming([1], [1])


@pytest.mark.parametrize("seed", range(24))
def test_reasoning_end_matches_reference_over_marker_dense_sequences(seed):
    """Both the full-sequence check and the per-step check must agree with the
    two-scan reference, on sequences where the markers (which share the suffix
    [2, 3]) collide and overlap constantly."""
    import random

    rnd = random.Random(seed)
    parser = KimiK3ReasoningParser(DummyTokenizer())

    for _ in range(200):
        head = [rnd.choice([1, 2, 3, 4]) for _ in range(rnd.randrange(0, 14))]
        delta = [rnd.choice([1, 2, 3, 4]) for _ in range(rnd.randrange(1, 5))]
        full = [*head, *delta]

        assert parser.is_reasoning_end(full) == _reference_is_reasoning_end(full)

        # The engine only calls the streaming check while reasoning is still
        # open, so that is the only case it has to agree on.
        if not _reference_is_reasoning_end(head):
            assert parser.is_reasoning_end_streaming(
                full, delta
            ) == _reference_is_reasoning_end(full), (head, delta)


# On ~1M-token prompts K3 sometimes skips the pre-filled think channel: it writes
# the reply directly and closes it with the response closer, never emitting
# <|close|>think<|sep|> or <|open|>response<|sep|>.
RESPONSE_CLOSE = f"{CLOSE}response{SEP}"
MESSAGE_CLOSE = f"{CLOSE}message{SEP}"
REPLY = "To find it:\n\n1. **Convert** the coordinates."


def _ids(text: str) -> list[int]:
    return DummyTokenizer().encode(text)


@pytest.mark.parametrize("prefix", ["", THINK_OPEN], ids=["prefix-consumed", "open"])
@pytest.mark.parametrize("tail", [RESPONSE_CLOSE + MESSAGE_CLOSE, RESPONSE_CLOSE])
def test_extract_reasoning_skipped_think_channel_is_content(prefix, tail):
    parser = KimiK3ReasoningParser(DummyTokenizer())
    request = ChatCompletionRequest(model="test-model", messages=[])

    reasoning, content = parser.extract_reasoning_content(
        prefix + REPLY + tail, request
    )

    assert reasoning is None
    assert content == REPLY


def test_delegating_parser_returns_skipped_think_reply_as_content():
    parser = ReasoningOnlyParser(_dummy_tokenizer())
    request = ChatCompletionRequest(model="test-model", messages=[])

    reasoning, content, tool_calls = parser.parse(
        REPLY + RESPONSE_CLOSE + MESSAGE_CLOSE, request
    )

    assert reasoning is None
    assert content == REPLY
    assert tool_calls == []


@pytest.mark.parametrize(
    "text",
    [
        f"step{THINK_CLOSE}{RESPONSE_OPEN}answer{RESPONSE_CLOSE}{MESSAGE_CLOSE}",
        f"{THINK_OPEN}step{THINK_CLOSE}{RESPONSE_OPEN}answer{RESPONSE_CLOSE}",
    ],
)
def test_response_close_after_a_closed_think_channel_keeps_the_reasoning(text):
    parser = KimiK3ReasoningParser(DummyTokenizer())
    request = ChatCompletionRequest(model="test-model", messages=[])

    reasoning, content = parser.extract_reasoning_content(text, request)

    assert reasoning == "step"
    assert content == "answer"


def test_is_reasoning_end_on_a_skipped_think_channel():
    parser = KimiK3ReasoningParser(DummyTokenizer())
    reply = [*OPEN_IDS, *_ids(REPLY)]

    assert parser.is_reasoning_end(reply) is False
    assert parser.is_reasoning_end([*reply, *_ids(RESPONSE_CLOSE)]) is True
    # A prior turn's response closer in the prompt does not end this turn.
    prompt = [*_ids("answer" + RESPONSE_CLOSE + MESSAGE_CLOSE), *OPEN_IDS]
    assert parser.is_reasoning_end(prompt) is False
    assert parser.is_reasoning_end_streaming(
        [*reply, *_ids(RESPONSE_CLOSE)], _ids(RESPONSE_CLOSE)[-2:]
    )


def _stream(parser, chunks, prompt_token_ids):
    request = ChatCompletionRequest(model="test-model", messages=[])
    reasoning, content = "", ""
    for i, chunk in enumerate(chunks):
        delta = parser.parse_delta(
            delta_text=chunk,
            delta_token_ids=_ids(chunk)
            if chunk not in (THINK_OPEN, THINK_CLOSE)
            else (OPEN_IDS if chunk == THINK_OPEN else CLOSE_IDS),
            request=request,
            prompt_token_ids=prompt_token_ids,
            finished=i == len(chunks) - 1,
        )
        if delta is not None:
            reasoning += delta.reasoning or ""
            content += delta.content or ""
    return reasoning, content


@pytest.mark.parametrize(
    "chunks",
    [
        [
            "To find it:",
            "\n\n1. **Convert** the coordinates.",
            RESPONSE_CLOSE,
            MESSAGE_CLOSE,
        ],
        # The closer split across steps must not leak into either field.
        [
            "To find it:\n\n1. **Convert** the coordinates.",
            CLOSE,
            "response",
            SEP,
            MESSAGE_CLOSE,
        ],
        [REPLY + RESPONSE_CLOSE + MESSAGE_CLOSE],
    ],
    ids=["closer-whole", "closer-split", "one-chunk"],
)
def test_streaming_skipped_think_channel_delivers_the_reply_as_content(chunks):
    parser = ReasoningOnlyParser(_dummy_tokenizer())

    reasoning, content = _stream(parser, chunks, prompt_token_ids=OPEN_IDS)

    assert content == REPLY
    # What had already streamed as reasoning cannot be recalled; it is the reply
    # (or a prefix of it) and never carries a marker fragment.
    assert REPLY.startswith(reasoning)
    assert "<|" not in reasoning


def test_streaming_closed_think_channel_is_unchanged():
    parser = ReasoningOnlyParser(_dummy_tokenizer())
    chunks = [
        "step",
        THINK_CLOSE,
        RESPONSE_OPEN + "answer",
        RESPONSE_CLOSE,
        MESSAGE_CLOSE,
    ]

    reasoning, content = _stream(parser, chunks, prompt_token_ids=OPEN_IDS)

    assert reasoning == "step"
    assert content == "answer"


class StructuralTokenizer(DummyTokenizer):
    """Response markers get their own ids too; the same text inside a longer
    string is ordinary characters, as with K3's special tokens."""

    def encode(self, text: str, *args, **kwargs) -> list[int]:
        markers = {RESPONSE_OPEN: [1, 5, 3], RESPONSE_CLOSE: [4, 5, 3]}
        return markers.get(text) or super().encode(text)


def _parse_pieces(
    pieces: list[str], *, streaming: bool, prompt: list[int] = OPEN_IDS
) -> tuple[str, str]:
    """Run model output pieces, one token-id chunk each, through the parser."""
    tokenizer = StructuralTokenizer()
    parser = ReasoningOnlyParser(cast(TokenizerLike, tokenizer))
    request = ChatCompletionRequest(model="test-model", messages=[])
    if not streaming:
        parser.set_prompt_token_ids(prompt)
        reasoning, content, _ = parser.parse(
            "".join(pieces),
            request,
            model_output_token_ids=[i for p in pieces for i in tokenizer.encode(p)],
        )
        return reasoning or "", content or ""
    reasoning, content = "", ""
    for i, piece in enumerate(pieces):
        delta = parser.parse_delta(
            delta_text=piece,
            delta_token_ids=tokenizer.encode(piece),
            request=request,
            prompt_token_ids=prompt,
            finished=i == len(pieces) - 1,
        )
        if delta is not None:
            reasoning += delta.reasoning or ""
            content += delta.content or ""
    return reasoning, content


@pytest.mark.parametrize("streaming", [False, True], ids=["full", "streaming"])
@pytest.mark.parametrize("marker", [RESPONSE_CLOSE, THINK_CLOSE])
def test_marker_quoted_in_reasoning_does_not_end_it(marker, streaming):
    """Only the marker's token ids leave the think channel, not its spelling."""
    quoted = f"The block ends with {marker} so I answer."
    pieces = [
        *quoted,
        THINK_CLOSE,
        RESPONSE_OPEN,
        "Answer.",
        RESPONSE_CLOSE,
        MESSAGE_CLOSE,
    ]

    assert _parse_pieces(pieces, streaming=streaming) == (quoted, "Answer.")
    assert _parse_pieces([*quoted], streaming=streaming) == (quoted, "")


def test_reopened_think_block_is_the_reasoning():
    pieces = [THINK_CLOSE, THINK_OPEN, "step", THINK_CLOSE, RESPONSE_OPEN, "Answer."]

    assert _parse_pieces(pieces, streaming=False) == ("step", "Answer.")


@pytest.mark.parametrize("streaming", [False, True], ids=["full", "streaming"])
@pytest.mark.parametrize("thought", ["", "step"])
def test_response_opener_without_think_close_ends_reasoning(thought, streaming):
    """No marker fragment reaches either field when the reply is then closed."""
    pieces = [thought, RESPONSE_OPEN, "Ans", "wer.", RESPONSE_CLOSE, MESSAGE_CLOSE]
    pieces = [p for p in pieces if p]

    assert _parse_pieces(pieces, streaming=streaming) == (thought, "Answer.")


def test_end_detection_and_token_count_follow_implicit_think_exits():
    tokenizer = StructuralTokenizer()
    parser = ReasoningOnlyParser(cast(TokenizerLike, tokenizer))
    reply = tokenizer.encode(REPLY)
    opener = tokenizer.encode(RESPONSE_OPEN)
    closer = tokenizer.encode(RESPONSE_CLOSE)

    assert parser.is_reasoning_end([*OPEN_IDS, *reply]) is False
    assert parser.is_reasoning_end([*OPEN_IDS, *reply, *opener]) is True
    # A skipped-channel reply holds no reasoning tokens.
    assert parser.count_reasoning_tokens([*reply, *closer]) == 0
    assert parser.count_reasoning_tokens([*reply, *opener, *reply]) == len(reply)


@pytest.mark.parametrize("with_close", [False, True])
def test_streaming_waits_for_marker_text_held_back_by_stop_strings(with_close):
    marker = (THINK_CLOSE if with_close else "") + RESPONSE_OPEN
    marker_ids = (CLOSE_IDS if with_close else []) + RESPONSE_OPEN_IDS
    # A stop string holds back the end of the text, but not its token ids.
    chunks = [
        ("pl", _ids("plan")),
        ("an" + marker[:8], marker_ids),
        (marker[8:24], _ids("ans")),
        (marker[24:] + "answer", _ids("wer")),
    ]
    parser = ReasoningOnlyParser(_dummy_tokenizer())
    request = ChatCompletionRequest(model="test-model", messages=[])
    reasoning, content = "", ""
    for i, (text, ids) in enumerate(chunks):
        delta = parser.parse_delta(text, ids, request, finished=i == len(chunks) - 1)
        if delta is not None:
            reasoning += delta.reasoning or ""
            content += delta.content or ""

    assert (reasoning, content) == ("plan", "answer")


def _structural_ids(*pieces: str) -> list[int]:
    return [i for piece in pieces for i in StructuralTokenizer().encode(piece)]


# A closed message ends the prompt after its response closer.
# continue_final_message ends it inside the final message's response channel:
# straight after the message header, or after that message's think channel.
CLOSED_PROMPT = _structural_ids(
    THINK_OPEN, THINK_CLOSE, RESPONSE_OPEN, "Hi.", RESPONSE_CLOSE, MESSAGE_CLOSE
)
CONTINUED_PROMPTS = {
    "reply": [*CLOSED_PROMPT, *_structural_ids(RESPONSE_OPEN, "Conclusion: ")],
    "reasoning_and_reply": _structural_ids(
        THINK_OPEN, "step", THINK_CLOSE, RESPONSE_OPEN, "Conclusion: "
    ),
}
continued_prompts = pytest.mark.parametrize(
    "prompt", CONTINUED_PROMPTS.values(), ids=CONTINUED_PROMPTS
)


@pytest.mark.parametrize("streaming", [False, True], ids=["full", "streaming"])
@pytest.mark.parametrize(
    "tail", [[], [RESPONSE_CLOSE, MESSAGE_CLOSE]], ids=["truncated", "closed"]
)
@continued_prompts
def test_prompt_ending_in_the_response_channel_continues_the_reply(
    prompt, tail, streaming
):
    pieces = ["it lets ", "clients upgrade.", *tail]

    assert _parse_pieces(pieces, streaming=streaming, prompt=prompt) == (
        "",
        "it lets clients upgrade.",
    )


def test_prompt_ending_in_a_closed_message_keeps_the_think_channel():
    """Only an open response channel, not a closed message, starts in content."""
    pieces = [THINK_OPEN, "step", THINK_CLOSE, RESPONSE_OPEN, "answer", RESPONSE_CLOSE]

    assert _parse_pieces(pieces, streaming=False, prompt=CLOSED_PROMPT) == (
        "step",
        "answer",
    )


@continued_prompts
def test_end_detection_and_token_count_follow_the_prompt_channel(prompt):
    parser = ReasoningOnlyParser(cast(TokenizerLike, StructuralTokenizer()))
    reply = _ids("it lets clients upgrade.")

    # The structured-output gate also starts a continued reply in content.
    assert parser.is_reasoning_end(prompt) is True
    parser.set_prompt_token_ids(prompt)
    assert parser.count_reasoning_tokens(reply) == 0
    parser.set_prompt_token_ids(OPEN_IDS)
    assert parser.count_reasoning_tokens(reply) == len(reply)
