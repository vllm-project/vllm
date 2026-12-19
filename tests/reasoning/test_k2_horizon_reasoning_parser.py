# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import string
from collections.abc import Sequence
from typing import cast
from unittest.mock import MagicMock

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.engine.parser_engine import ReasoningEnd
from vllm.parser.parser_manager import ParserManager
from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.k2_horizon_reasoning_parser import K2HorizonReasoningParser
from vllm.renderers import BaseRenderer
from vllm.tokenizers import TokenizerLike

pytestmark = pytest.mark.skip_global_cleanup

EFFORT_TOKENS = {
    "high": ("<ifm|think>", "</ifm|think>"),
    "medium": ("<ifm|think_fast>", "</ifm|think_fast>"),
    "low": ("<ifm|think_faster>", "</ifm|think_faster>"),
}
TOOL_CALLS_START = "<ifm|tool_calls>"


class K2Tokenizer:
    def __init__(self) -> None:
        special_tokens = [
            token for token_pair in EFFORT_TOKENS.values() for token in token_pair
        ] + [TOOL_CALLS_START]
        tokens = special_tokens + list(string.printable)
        self._vocab = {token: index for index, token in enumerate(tokens, start=1)}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str) -> list[int]:
        tokens: list[int] = []
        position = 0
        specials = sorted(EFFORT_TOKENS["high"] + (TOOL_CALLS_START,), key=len)
        while position < len(text):
            for special in specials:
                if text.startswith(special, position):
                    tokens.append(self._vocab[special])
                    position += len(special)
                    break
            else:
                tokens.append(self._vocab[text[position]])
                position += 1
        return tokens

    def decode(
        self,
        ids: Sequence[int] | int,
        skip_special_tokens: bool = False,
    ) -> str:
        del skip_special_tokens
        if isinstance(ids, int):
            ids = [ids]
        inverse_vocab = {token_id: token for token, token_id in self._vocab.items()}
        return "".join(inverse_vocab[token_id] for token_id in ids)


def _k2_tokenizer() -> TokenizerLike:
    return cast(TokenizerLike, K2Tokenizer())


def _request(**kwargs) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="k2-horizon",
        messages=[{"role": "user", "content": "test"}],
        **kwargs,
    )


@pytest.mark.parametrize("effort", ["high", "medium", "low"])
def test_reasoning_effort_selects_tokens(effort: str):
    parser = K2HorizonReasoningParser(
        _k2_tokenizer(),
        chat_template_kwargs={"reasoning_effort": effort},
    )

    assert (parser.start_token, parser.end_token) == EFFORT_TOKENS[effort]


def test_reasoning_effort_precedence_and_default():
    tokenizer = _k2_tokenizer()
    request = _request(
        reasoning_effort="medium",
        chat_template_kwargs={"reasoning_effort": "low"},
    )
    resolved_kwargs = BaseRenderer.resolve_chat_params(
        MagicMock(chat_template_config=None),
        request.build_chat_params(),
        template_kwargs={"reasoning_effort": "high"},
    ).chat_template_kwargs

    parser = K2HorizonReasoningParser(
        tokenizer,
        chat_template_kwargs=resolved_kwargs,
    )
    default_parser = K2HorizonReasoningParser(tokenizer)

    assert parser.start_token == EFFORT_TOKENS["medium"][0]
    assert default_parser.start_token == EFFORT_TOKENS["high"][0]


@pytest.mark.parametrize("effort", ["none", "unknown", None])
def test_invalid_reasoning_effort_raises(effort: str | None):
    with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
        K2HorizonReasoningParser(
            _k2_tokenizer(),
            chat_template_kwargs={"reasoning_effort": effort},
        )


def test_non_streaming_explicit_and_implicit_boundaries():
    parser = K2HorizonReasoningParser(_k2_tokenizer())
    request = _request()

    assert parser.extract_reasoning("<ifm|think>plan</ifm|think>answer", request) == (
        "plan",
        "answer",
    )
    assert parser.extract_reasoning(
        f"plan{TOOL_CALLS_START}<ifm|tool_call>ping</ifm|tool_call>", request
    ) == (
        "plan",
        f"{TOOL_CALLS_START}<ifm|tool_call>ping</ifm|tool_call>",
    )


def test_unfinished_reasoning_matches_streaming():
    """Output cut off before any boundary is reasoning in both modes."""
    output = "<ifm|think>still planning"
    streaming_parser = K2HorizonReasoningParser(_k2_tokenizer())
    delta = streaming_parser.extract_reasoning_streaming(
        previous_text="",
        current_text=output,
        delta_text=output,
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
    )
    assert delta is not None
    assert (delta.reasoning, delta.content) == ("still planning", None)

    parser = K2HorizonReasoningParser(_k2_tokenizer())
    assert parser.extract_reasoning(output, _request()) == ("still planning", None)


@pytest.mark.parametrize("reasoning", ["plan", " ", "\n", " \n"])
def test_character_split_reasoning_stream(reasoning: str):
    parser = K2HorizonReasoningParser(_k2_tokenizer())
    reasoning_parts: list[str] = []
    content_parts: list[str] = []

    for char in f"{reasoning}</ifm|think>answer":
        delta = parser.extract_reasoning_streaming(
            previous_text="",
            current_text="",
            delta_text=char,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
        )
        if delta is not None:
            if delta.reasoning is not None:
                reasoning_parts.append(delta.reasoning)
            if delta.content is not None:
                content_parts.append(delta.content)

    assert "".join(reasoning_parts) == reasoning
    assert "".join(content_parts) == "answer"


def test_latest_boundary_controls_reasoning_state():
    tokenizer = _k2_tokenizer()
    parser = K2HorizonReasoningParser(tokenizer)
    vocab = tokenizer.get_vocab()

    assert parser.is_reasoning_end([vocab["<ifm|think>"], vocab[TOOL_CALLS_START]])
    assert not parser.is_reasoning_end([vocab[TOOL_CALLS_START], vocab["<ifm|think>"]])


@pytest.mark.parametrize(
    "boundary",
    ["</ifm|think>answer", f"{TOOL_CALLS_START}<ifm|tool_call>ping</ifm|tool_call>"],
)
def test_end_detection_matches_extraction(boundary: str):
    """The structured-output gate must see reasoning end where extraction
    splits, on a parser that never streamed (as the gate's own instance)."""
    tokenizer = _k2_tokenizer()
    output = f"<ifm|think>plan{boundary}"
    parser = K2HorizonReasoningParser(tokenizer)
    reasoning, content = parser.extract_reasoning(output, _request())
    assert content is not None
    ids = tokenizer.encode(output)
    end = len(tokenizer.encode(f"<ifm|think>{reasoning}"))
    implicit = boundary.startswith(TOOL_CALLS_START)

    assert not parser.is_reasoning_end(ids[:end])
    assert parser.is_reasoning_end(ids[: end + 1])
    assert not parser.is_reasoning_end_streaming(ids[:end], ids[end - 1 : end])
    assert parser.is_reasoning_end_streaming(ids[: end + 1], ids[end : end + 1])
    assert parser.find_reasoning_end(ids) == ReasoningEnd(end, implicit)
    assert (ids[end] in parser.implicit_reasoning_end_token_ids) == implicit
    assert parser.extract_content_ids(ids) == tokenizer.encode(content)


def _composed_parser(tokenizer: TokenizerLike):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    request = _request(tools=tools, tool_choice="auto")
    parser_cls = ParserManager.get_parser(
        tool_parser_name="k2_horizon",
        reasoning_parser_name="k2_horizon",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    parser = parser_cls(
        tokenizer,
        request.tools,
        chat_template_kwargs={"reasoning_effort": "high"},
    )
    return parser, request


def test_composed_streaming_reasoning_to_tool_handoff():
    tokenizer = _k2_tokenizer()
    parser, request = _composed_parser(tokenizer)
    output = "plan<ifm|tool_calls><ifm|tool_call>ping</ifm|tool_call></ifm|tool_calls>"
    reasoning_parts: list[str] = []
    tool_names: list[str] = []

    for index, char in enumerate(output):
        delta = parser.parse_delta(
            delta_text=char,
            delta_token_ids=tokenizer.encode(char),
            request=request,
            prompt_token_ids=[] if index == 0 else None,
            finished=index == len(output) - 1,
        )
        if delta is not None:
            if delta.reasoning is not None:
                reasoning_parts.append(delta.reasoning)
            tool_names.extend(
                tool_call.function.name
                for tool_call in delta.tool_calls
                if tool_call.function is not None
                and tool_call.function.name is not None
            )

    assert "".join(reasoning_parts) == "plan"
    assert tool_names == ["ping"]


def test_composed_streaming_empty_reasoning_before_tool_call():
    """An empty think block streamed token by token before a tool call must
    surface as reasoning="" so the Responses output keeps a reasoning item."""
    tokenizer = _k2_tokenizer()
    parser, request = _composed_parser(tokenizer)
    output = (
        "<ifm|think></ifm|think>"
        "<ifm|tool_calls><ifm|tool_call>ping</ifm|tool_call></ifm|tool_calls>"
    )
    token_ids = tokenizer.encode(output)
    reasoning_parts: list[str] = []
    tool_names: list[str] = []

    for index, token_id in enumerate(token_ids):
        delta = parser.parse_delta(
            delta_text=tokenizer.decode([token_id]),
            delta_token_ids=[token_id],
            request=request,
            prompt_token_ids=[] if index == 0 else None,
            finished=index == len(token_ids) - 1,
        )
        if delta is not None:
            if delta.reasoning is not None:
                reasoning_parts.append(delta.reasoning)
            tool_names.extend(
                tool_call.function.name
                for tool_call in delta.tool_calls
                if tool_call.function is not None
                and tool_call.function.name is not None
            )

    assert reasoning_parts == [""]
    assert tool_names == ["ping"]


def test_reasoning_parser_registered():
    assert (
        ReasoningParserManager.get_reasoning_parser("k2_horizon")
        is K2HorizonReasoningParser
    )
