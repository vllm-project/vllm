# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for the MuseGlimmer ATEM tool parser and reasoning parser.

MuseGlimmer writes every turn as a sequence of channel-scoped messages rather
than JSON, so the two parsers are tested together: the reasoning parser strips
the reasoning span and forwards the remaining channels as content, and the tool
parser reads ATEM markup out of those channels.

Four areas, in order:

  1. non-streaming tool-call extraction, including channel scoping (an
     `<atem:invoke>` echoed inside reasoning must never become a call);
  2. the reasoning -> tool-parser handoff, which regressed once by returning
     `content=None` and starving the tool parser;
  3. streaming, where markers routinely straddle chunk boundaries, plus
     truncation isolation for an unterminated `to=self` block;
  4. tool-name normalization against the tools registered on the request.

These drive the parsers directly and need no checkpoint. The tests that require
a real tokenizer live in `test_muse_glimmer_parse_delta.py`.
"""

import json
from types import SimpleNamespace
from typing import cast

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.reasoning.muse_glimmer_reasoning_parser import MuseGlimmerReasoningParser
from vllm.reasoning.muse_reasoning_parser import MuseReasoningParser
from vllm.tool_parsers.muse_glimmer_tool_parser import MuseGlimmerToolParser
from vllm.v1.token_buffer import TokenBuffer, TokenIdsView

R: MuseGlimmerReasoningParser
T: MuseGlimmerToolParser


@pytest.fixture(autouse=True)
def _fresh_parsers():
    """Give each test request-scoped parser state through the real constructors."""
    global R, T
    R = MuseGlimmerReasoningParser(object())
    T = MuseGlimmerToolParser(object())


# Any framing token that must NEVER appear in surfaced reasoning/content.
_FRAMING = [
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "<|eot|>",
    "to=self",
    "to=user",
    "to=read.read",
    "<atem:",
]


class _FakeReq:
    """Minimal ChatCompletionRequest stand-in (no registered tools)."""

    tools = None


def _fake_req() -> ChatCompletionRequest:
    return cast(ChatCompletionRequest, _FakeReq())


# The parsers accept a missing request at runtime.
_NO_REQ = cast(ChatCompletionRequest, None)


def _req(*names: str) -> ChatCompletionRequest:
    """A request with `names` registered as tools."""
    return cast(
        ChatCompletionRequest,
        SimpleNamespace(
            tools=[SimpleNamespace(function=SimpleNamespace(name=n)) for n in names]
        ),
    )


def _call(name):
    """One tool-call turn invoking `name`."""
    return (
        f"<|start|>assistant to={name}<|message|>"
        f'<atem:function_calls>\n<atem:invoke name="{name}">\n'
        f'<atem:parameter name="city">Paris</atem:parameter>\n'
        f"</atem:invoke>\n</atem:function_calls>"
    )


# ---------------------------------------------------------------- tool calls


def test_single_tool_call_after_reasoning():
    raw = (
        "to=self<|message|>Let me check the weather.<|eom|>"
        "<|start|>assistant to=weather.get<|message|>"
        '<atem:function_calls>\n<atem:invoke name="weather.get">\n'
        '<atem:parameter name="city">Paris</atem:parameter>\n'
        '<atem:parameter name="units">celsius</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    )
    out = MuseGlimmerToolParser.extract_tool_calls(T, raw, _NO_REQ)
    assert out.tools_called and len(out.tool_calls) == 1
    assert out.tool_calls[0].function.name == "weather.get"
    assert json.loads(out.tool_calls[0].function.arguments) == {
        "city": "Paris",
        "units": "celsius",
    }


def test_parallel_calls_across_eom_boundaries():
    raw = (
        "<|start|>assistant to=math.add<|message|>"
        '<atem:function_calls>\n<atem:invoke name="math.add">\n'
        '<atem:parameter name="a">1</atem:parameter>\n'
        '<atem:parameter name="b">2</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eom|>"
        "<|start|>assistant to=math.mul<|message|>"
        '<atem:function_calls>\n<atem:invoke name="math.mul">\n'
        '<atem:parameter name="a">3</atem:parameter>\n'
        '<atem:parameter name="b">4</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    )
    out = MuseGlimmerToolParser.extract_tool_calls(T, raw, _NO_REQ)
    assert out.tools_called and len(out.tool_calls) == 2, len(out.tool_calls)
    assert [t.function.name for t in out.tool_calls] == ["math.add", "math.mul"]
    # JSON-typed values decode to ints
    assert json.loads(out.tool_calls[0].function.arguments) == {"a": 1, "b": 2}


def test_echoed_invoke_in_reasoning_is_not_parsed():
    """Channel scoping: an invoke quoted inside reasoning is not a call."""
    raw = (
        'to=self<|message|>I could call <atem:invoke name="evil.fn">'
        '<atem:parameter name="x">1</atem:parameter></atem:invoke> '
        "but I will not.<|eom|>"
        "<|start|>assistant to=user<|message|>The answer is 42.<|eot|>"
    )
    out = MuseGlimmerToolParser.extract_tool_calls(T, raw, _NO_REQ)
    assert not out.tools_called, "channel scoping failed -- echoed invoke parsed!"
    assert out.content == "The answer is 42.", repr(out.content)


def test_plain_answer_yields_no_tool_calls():
    out = MuseGlimmerToolParser.extract_tool_calls(
        T, "to=user<|message|>Just a plain answer.<|eot|>", _NO_REQ
    )
    assert not out.tools_called


def test_json_object_array_and_bool_params_decode():
    raw = (
        "<|start|>assistant to=api.call<|message|>"
        '<atem:function_calls>\n<atem:invoke name="api.call">\n'
        '<atem:parameter name="payload">{"nested": [1, 2, 3]}</atem:parameter>\n'
        '<atem:parameter name="flag">true</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    )
    out = MuseGlimmerToolParser.extract_tool_calls(T, raw, _NO_REQ)
    assert json.loads(out.tool_calls[0].function.arguments) == {
        "payload": {"nested": [1, 2, 3]},
        "flag": True,
    }


# ------------------------------------------------- reasoning -> tool handoff


def test_reasoning_to_toolcall_handoff():
    """The regression: content=None here starved the tool parser."""
    raw = (
        " to=self<|message|>Let me call the tool.<|eom|>"
        "<|start|>assistant to=weather.get<|message|>"
        '<atem:function_calls>\n<atem:invoke name="weather.get">\n'
        '<atem:parameter name="city">Paris</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )
    reasoning, content = MuseGlimmerReasoningParser.extract_reasoning(R, raw, _NO_REQ)
    assert reasoning == "Let me call the tool.", repr(reasoning)
    assert content is not None and "<atem:invoke" in content, repr(content)
    out = MuseGlimmerToolParser.extract_tool_calls(T, content, _NO_REQ)
    assert out.tools_called and len(out.tool_calls) == 1
    assert out.tool_calls[0].function.name == "weather.get"


def test_reasoning_then_user_answer():
    raw = (
        " to=self<|message|>thinking<|eom|>"
        "<|start|>assistant to=user<|message|>The answer is 42.<|eot|>"
    )
    reasoning, content = MuseGlimmerReasoningParser.extract_reasoning(R, raw, _NO_REQ)
    assert reasoning == "thinking", repr(reasoning)
    assert content == "The answer is 42.", repr(content)
    assert not MuseGlimmerToolParser.extract_tool_calls(
        T, content, _NO_REQ
    ).tools_called


def test_plain_content_without_framing_passes_through():
    reasoning, content = MuseGlimmerReasoningParser.extract_reasoning(
        R, "Just a direct answer.", _NO_REQ
    )
    assert reasoning is None and content == "Just a direct answer.", (
        reasoning,
        content,
    )


def test_reasoning_then_parallel_calls():
    raw = (
        " to=self<|message|>need two calls<|eom|>"
        "<|start|>assistant to=math.add<|message|>"
        '<atem:function_calls>\n<atem:invoke name="math.add">\n'
        '<atem:parameter name="a">1</atem:parameter>\n</atem:invoke>\n'
        "</atem:function_calls><|eom|>"
        "<|start|>assistant to=math.mul<|message|>"
        '<atem:function_calls>\n<atem:invoke name="math.mul">\n'
        '<atem:parameter name="a">3</atem:parameter>\n</atem:invoke>\n'
        "</atem:function_calls><|eot|>"
    )
    reasoning, content = MuseGlimmerReasoningParser.extract_reasoning(R, raw, _NO_REQ)
    assert reasoning == "need two calls", repr(reasoning)
    assert content is not None
    out = MuseGlimmerToolParser.extract_tool_calls(T, content, _NO_REQ)
    assert [t.function.name for t in out.tool_calls] == ["math.add", "math.mul"], (
        out.tool_calls
    )


# ----------------------------------------------------------------- streaming


def _stream(raw: str, chunk: int):
    """Feed `raw` incrementally in `chunk`-char steps through BOTH streaming
    parsers; return (reasoning, content, tool_calls)."""
    reasoning, content, toolcalls = [], [], []
    prev = ""
    i = 0
    while i < len(raw):
        cur = raw[: i + chunk]
        delta = cur[len(prev) :]
        dm = MuseGlimmerReasoningParser.extract_reasoning_streaming(
            R, prev, cur, delta, [], [], []
        )
        if dm is not None:
            if dm.reasoning:
                reasoning.append(dm.reasoning)
            content_delta = getattr(dm, "content", None)
            # Tool-channel content is an internal handoff to the tool parser,
            # not client-visible content from the unified parser.
            if content_delta and "<atem:function_calls>" not in content_delta:
                content.append(content_delta)
        dt = MuseGlimmerToolParser.extract_tool_calls_streaming(
            T, prev, cur, delta, [], [], [], _fake_req()
        )
        if dt is not None and dt.tool_calls:
            toolcalls.extend(dt.tool_calls)
        prev = cur
        i += chunk
    return "".join(reasoning), "".join(content), toolcalls


def _fn_of(tc):
    fn = tc.function
    if isinstance(fn, dict):
        return fn.get("name"), fn.get("arguments")
    return fn.name, fn.arguments


RAW_TOOLCALL = (
    " to=self<|message|>I should read the hostname file to answer.<|eom|>"
    "<|start|>assistant to=read.read<|message|>"
    '<atem:function_calls>\n<atem:invoke name="read.read">\n'
    '<atem:parameter name="path">/etc/hostname</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)

RAW_ANSWER = (
    " to=self<|message|>Think about it.<|eom|>"
    "<|start|>assistant to=user<|message|>The answer is 42.<|eot|>"
)

# NO closing <|eom|> -> truncated CoT
RAW_TRUNCATED = (
    " to=self<|message|>Maybe I should call "
    '<atem:function_calls>\n<atem:invoke name="read.read">\n'
    '<atem:parameter name="path">/etc/hostname</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls> but wait"
)


def _check_toolcall_stream(chunk):
    reasoning, content, tcs = _stream(RAW_TOOLCALL, chunk)
    # (a) no framing token leaks into reasoning or content
    for f in _FRAMING:
        assert f not in reasoning, (
            f"framing {f!r} leaked into reasoning (chunk={chunk})"
        )
        assert f not in content, f"framing {f!r} leaked into content (chunk={chunk})"
    # (b) exactly one tool_call with correct name + args
    assert len(tcs) == 1, f"expected 1 tool_call, got {len(tcs)} (chunk={chunk})"
    name, args = _fn_of(tcs[0])
    assert name == "read.read", name
    assert json.loads(args) == {"path": "/etc/hostname"}, args
    assert tcs[0].index == 0 and tcs[0].type == "function" and tcs[0].id
    # (c) reasoning captured separately and clean
    assert reasoning == "I should read the hostname file to answer.", repr(reasoning)
    assert content == "", repr(content)


def test_streaming_toolcall_chunk3():
    _check_toolcall_stream(3)


def test_streaming_toolcall_charwise():
    # worst case: markers arrive one char at a time (mid-marker deltas)
    _check_toolcall_stream(1)


def test_streaming_toolcall_bigchunks():
    _check_toolcall_stream(17)


def test_streaming_reasoning_then_content():
    reasoning, content, tcs = _stream(RAW_ANSWER, 3)
    for f in _FRAMING:
        assert f not in reasoning and f not in content, f
    assert reasoning == "Think about it.", repr(reasoning)
    assert content == "The answer is 42.", repr(content)
    assert tcs == []


def test_truncated_cot_no_toolcall_nonstreaming():
    out = MuseGlimmerToolParser.extract_tool_calls(T, RAW_TRUNCATED, _fake_req())
    assert not out.tools_called and out.tool_calls == []
    # partial reasoning must still be recovered by the reasoning parser
    reasoning, _ = MuseGlimmerReasoningParser.extract_reasoning(
        R, RAW_TRUNCATED, _fake_req()
    )
    assert reasoning and "Maybe I should call" in reasoning, repr(reasoning)


def test_truncated_cot_no_toolcall_streaming():
    _, _, tcs = _stream(RAW_TRUNCATED, 3)
    assert tcs == [], f"truncated CoT invoke leaked as streaming tool call: {tcs}"


# ------------------------------------------------------- name normalization
#
# MuseGlimmer emits `get_weather.get_weather` for a bare-registered
# `get_weather`, and `weather.get` verbatim for a namespaced one. The parser
# normalizes against the tools actually registered on the request.


def test_doubled_bare_name_collapses():
    out = MuseGlimmerToolParser.extract_tool_calls(
        T, _call("get_weather.get_weather"), _req("get_weather")
    )
    assert out.tools_called and out.tool_calls[0].function.name == "get_weather", (
        out.tool_calls[0].function.name
    )


def test_bare_name_with_any_suffix_collapses():
    out = MuseGlimmerToolParser.extract_tool_calls(
        T, _call("Bash.command"), _req("Bash")
    )
    assert out.tool_calls[0].function.name == "Bash"


def test_namespaced_name_preserved():
    out = MuseGlimmerToolParser.extract_tool_calls(
        T, _call("weather.get"), _req("weather.get")
    )
    assert out.tool_calls[0].function.name == "weather.get"


def test_unregistered_namespace_is_preserved():
    # Suffix-only matching can silently dispatch a tool from the wrong namespace.
    out = MuseGlimmerToolParser.extract_tool_calls(
        T, _call("foo.get_weather"), _req("get_weather")
    )
    assert out.tool_calls[0].function.name == "foo.get_weather"


def test_trailing_segment_ambiguous_left_alone():
    # two registered tools share leaf 'get' -> ambiguous -> do NOT rewrite
    out = MuseGlimmerToolParser.extract_tool_calls(
        T, _call("x.get"), _req("weather.get", "time.get")
    )
    assert out.tool_calls[0].function.name == "x.get"


def test_no_registered_tools_passthrough():
    out = MuseGlimmerToolParser.extract_tool_calls(
        T, _call("get_weather.get_weather"), _NO_REQ
    )
    assert out.tool_calls[0].function.name == "get_weather.get_weather"


def test_exact_match_kept():
    out = MuseGlimmerToolParser.extract_tool_calls(
        T, _call("get_weather"), _req("get_weather")
    )
    assert out.tool_calls[0].function.name == "get_weather"


def test_named_custom_tool_choice_skips_structured_outputs():
    # Custom tools ride the function shim; a named custom choice must skip
    # the base adjust_request like a named function choice does.
    request = ResponsesRequest(
        input="hi",
        tools=[{"type": "custom", "name": "emit_command"}],
        tool_choice={"type": "custom", "name": "emit_command"},
    )
    T.adjust_request(request)
    assert request.structured_outputs is None


@pytest.mark.parametrize("chunk", [1, 3, 100])
def test_recipient_less_content_keeps_glimmer_behavior(chunk):
    """The shared Muse implementation must not reclassify Glimmer content."""
    raw = "<|message|>Hello.<|eot|>"
    assert T.extract_tool_calls(raw, _NO_REQ).content == "Hello."
    assert R.extract_reasoning(raw, _NO_REQ) == (None, raw)
    content, reasoning = [], []
    for end in range(chunk, len(raw) + chunk, chunk):
        previous, current = raw[: max(0, end - chunk)], raw[:end]
        delta = T.extract_tool_calls_streaming(
            previous, current, current[len(previous) :], [], [], [], _fake_req()
        )
        if delta:
            content.append(delta.content or "")
            reasoning.append(delta.reasoning or "")
    assert "".join(content) == "Hello."
    assert "".join(reasoning) == ""


class _CountingTokenizer:
    """Minimal token-per-piece tokenizer that records the largest slice decoded."""

    _PIECES = (
        "<|start|>",
        "<|message|>",
        "<|eom|>",
        "<|eot|>",
        "assistant",
        "user",
        " to=self",
        " to=user",
        " to=read.read",
        "<atem:function_calls>",
        "<atem:",
        "function_calls>",
        '<atem:invoke name="read.read">',
        "pad",
        "think",
    )

    def __init__(self) -> None:
        self._vocab = {p: i + 1 for i, p in enumerate(self._PIECES)}
        self._inv = {i: p for p, i in self._vocab.items()}
        self.max_decoded_len = 0

    def get_vocab(self) -> dict[str, int]:
        return self._vocab

    def encode_pieces(self, *pieces: str) -> list[int]:
        return [self._vocab[p] for p in pieces]

    def decode(self, ids: list[int]) -> str:
        self.max_decoded_len = max(self.max_decoded_len, len(ids))
        return "".join(self._inv[i] for i in ids)


@pytest.mark.parametrize(
    "parser_cls",
    [MuseGlimmerReasoningParser, MuseReasoningParser],
)
def test_is_reasoning_end_streaming_avoids_full_prompt_decode(parser_cls):
    """Streaming reasoning-end checks must stay O(1) over long prompts."""
    tok = _CountingTokenizer()
    parser = parser_cls(tok)
    prompt_buf = TokenBuffer(
        tok.encode_pieces("<|start|>", "user", "<|message|>")
        + [tok._vocab["pad"]] * 20_000
        + tok.encode_pieces(
            "<|eot|>", "<|start|>", "assistant", " to=self", "<|message|>"
        )
    )
    assert parser.is_reasoning_end(prompt_buf) is False
    assert tok.max_decoded_len <= 32

    # Normal reasoning tokens must not decode the 20k-token prompt.
    view = TokenIdsView(prompt_buf, tok.encode_pieces("think"))
    assert parser.is_reasoning_end_streaming(view, [tok._vocab["think"]]) is False
    assert tok.max_decoded_len <= 32

    # ATEM tag echoed inside reasoning stays False without decoding the prompt.
    echo_view = TokenIdsView(
        prompt_buf, tok.encode_pieces("think", "<atem:", "function_calls>")
    )
    assert (
        parser.is_reasoning_end_streaming(echo_view, [tok._vocab["function_calls>"]])
        is False
    )
    assert tok.max_decoded_len <= 32

    # Real tool channel with `<atem:function_calls>` split across tokens flips
    # True and still only decodes the active assistant turn.
    tool_prefix = tok.encode_pieces(
        "think",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to=read.read",
        "<|message|>",
        "<atem:",
    )
    partial_view = TokenIdsView(prompt_buf, tool_prefix)
    assert (
        parser.is_reasoning_end_streaming(partial_view, [tok._vocab["<atem:"]]) is False
    )
    full_view = TokenIdsView(prompt_buf, tool_prefix + [tok._vocab["function_calls>"]])
    assert (
        parser.is_reasoning_end_streaming(full_view, [tok._vocab["function_calls>"]])
        is True
    )
    assert tok.max_decoded_len <= 32

    # Trailing incomplete `<|start|>` must not hide an already-opened tool call.
    trailing_start = TokenIdsView(
        prompt_buf,
        tool_prefix + tok.encode_pieces("function_calls>", "<|start|>"),
    )
    assert parser.is_reasoning_end(trailing_start) is True
    assert tok.max_decoded_len <= 32


@pytest.mark.parametrize(
    "parser_cls",
    [MuseGlimmerReasoningParser, MuseReasoningParser],
)
def test_is_reasoning_end_char_tokenized_assistant_role(parser_cls):
    """Multi-token `assistant` headers (char-level tokenizer) classify cleanly."""
    from tests.entrypoints.unit_tests.tool_use.test_muse import _CharTokenizer

    tok = _CharTokenizer()
    parser = parser_cls(tok)
    prompt = TokenBuffer(
        tok.encode(
            "<|start|>user<|message|>"
            + "x" * 2_000
            + "<|eot|><|start|>assistant to=self<|message|>"
        )
    )
    output = tok.encode(
        "Plan.<|eom|><|start|>assistant to=read.read<|message|><atem:function_calls>"
    )
    assert parser.is_reasoning_end(prompt) is False
    view = TokenIdsView(prompt, output)
    assert parser.is_reasoning_end(view) is True
    assert parser.is_reasoning_end_streaming(view, output[-1:]) is True
    # Trailing incomplete `<|start|>` at EOF must not hide the open tool call.
    partial_eof = TokenIdsView(prompt, output + tok.encode("<|start|>"))
    assert parser.is_reasoning_end(partial_eof) is True
    # A non-assistant role sharing the prefix (`assistantfoo`) starts a new
    # non-assistant section rather than matching `assistant`.
    other_role = TokenIdsView(
        prompt, output + tok.encode("<|start|>assistantfoo<|message|>")
    )
    assert parser.is_reasoning_end(other_role) is False


def test_is_reasoning_end_streaming_rechecks_split_assistant_role():
    """Completing a split `<|start|>assistant` header rechecks buffered calls."""
    from tests.entrypoints.unit_tests.tool_use.test_muse import _CharTokenizer
    from vllm.parser.abstract_parser import DelegatingParser
    from vllm.tool_parsers.muse_tool_parser import MuseToolParser

    class _LegacyMuseParser(DelegatingParser):
        reasoning_parser_cls = MuseReasoningParser
        tool_parser_cls = MuseToolParser

    tok = _CharTokenizer()
    chunk1 = (
        "to=self<|message|>Plan.<|eom|>"
        "<|start|>assistant to=read.read<|message|>"
        '<atem:function_calls><atem:invoke name="read.read">'
        '<atem:parameter name="path">/etc/hostname</atem:parameter>'
        "</atem:invoke></atem:function_calls><|eom|><|start|>assist"
    )
    chunk2 = "ant to=user<|message|>Done."
    ids1 = tok.encode(chunk1)
    ids2 = tok.encode(chunk2)

    reasoner = MuseReasoningParser(tok)
    prompt = tok.encode("<|start|>user<|message|>hi<|eot|><|start|>assistant ")
    buf = TokenBuffer(prompt)
    v1 = TokenIdsView(buf, ids1)
    assert reasoner.is_reasoning_end(v1) is False
    assert reasoner.is_reasoning_end_streaming(v1, ids1) is False

    v2 = TokenIdsView(buf, ids1 + ids2)
    assert reasoner.is_reasoning_end(v2) is True
    assert reasoner.is_reasoning_end_streaming(v2, ids2) is True

    # Streaming extraction via DelegatingParser must transition on chunk2 and
    # emit the tool call rather than leaking ATEM markup as content.
    delegating = _LegacyMuseParser(tok)
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "read.read"}}],
    )
    d1 = delegating.parse_delta(
        chunk1, ids1, request, prompt_token_ids=prompt, finished=False
    )
    d2 = delegating.parse_delta(chunk2, ids2, request, finished=True)
    streamed_content = "".join(d.content or "" for d in (d1, d2) if d)
    tool_names = [
        tc.function.name
        for d in (d1, d2)
        if d and d.tool_calls
        for tc in d.tool_calls
        if tc.function and tc.function.name
    ]
    assert "<atem:" not in streamed_content
    assert tool_names == ["read.read"]
