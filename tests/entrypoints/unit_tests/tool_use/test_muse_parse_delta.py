# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""parse_delta-level regression tests for the Muse parsers.

These drive the UNIFIED parser-engine streaming API the serving layer actually
uses (`DelegatingParser.parse_delta`), NOT the `extract_*_streaming` methods
directly. This is the coverage that was missing when a live no-tools streaming
request leaked raw harmony framing into `content`: the phase machine marked
`reasoning_ended=True` at the prompt boundary (because `is_reasoning_end` on
a prompt with no `to=self` wrongly returned True), skipping the reasoning
phase for the whole generation.

Requires a real Muse tokenizer; skipped if the checkpoint is unavailable.
"""

import json
import os

import pytest

CKPT = os.environ.get("MUSE_CKPT", "")

pytestmark = pytest.mark.skipif(
    not os.path.isdir(CKPT), reason=f"Muse checkpoint not found at {CKPT}"
)

_FRAMING = [
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "<|eot|>",
    "to=self",
    "to=user",
    "<atem:",
]

PROMPT = "<|start|>user<|message|>hi<|eom|><|start|>assistant"


class _Req:
    tools = None
    tool_choice = None
    include_reasoning = True


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True)


@pytest.fixture(scope="module")
def parser_cls():
    from vllm.parser import ParserManager

    return ParserManager.get_parser(
        tool_parser_name="muse",
        reasoning_parser_name="muse",
        enable_auto_tools=True,
    )


def _drive(parser_cls, tok, gen_text, req=None, chunk=1):
    """Feed gen_text token-by-token through parse_delta (as serving does)."""
    from vllm.parser.abstract_parser import StreamState

    if req is None:
        req = _Req()
    parser = parser_cls(tok)
    parser._stream_state = StreamState()
    prompt_ids = tok.encode(PROMPT, add_special_tokens=False)
    gen_ids = tok.encode(gen_text, add_special_tokens=False)
    reasoning, content, tools = [], [], []
    for i in range(0, len(gen_ids), chunk):
        delta_ids = gen_ids[i : i + chunk]
        dm = parser.parse_delta(
            tok.decode(delta_ids),
            delta_ids,
            req,
            prompt_token_ids=prompt_ids if i == 0 else None,
            finished=(i + chunk >= len(gen_ids)),
        )
        if dm is None:
            continue
        if getattr(dm, "reasoning", None):
            reasoning.append(dm.reasoning)
        if getattr(dm, "content", None):
            content.append(dm.content)
        for tc in getattr(dm, "tool_calls", None) or []:
            fn = tc.function
            name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
            args = (
                fn.get("arguments")
                if isinstance(fn, dict)
                else getattr(fn, "arguments", None)
            )
            tools.append((tc.index, name, args))
    return "".join(reasoning), "".join(content), tools


def _assert_no_framing(text):
    for f in _FRAMING:
        assert f not in text, f"framing {f!r} leaked: {text!r}"


def test_parse_delta_no_tools_reasoning_then_answer(parser_cls, tok):
    # The core regression: reasoning phase must stay active for a no-tools turn.
    reasoning, content, tools = _drive(
        parser_cls,
        tok,
        " to=self<|message|>Let me think step by step about the sum.<|eom|>"
        "<|start|>assistant to=user<|message|>The answer is 42.<|eot|>",
    )
    _assert_no_framing(content)
    assert reasoning == "Let me think step by step about the sum.", repr(reasoning)
    assert content == "The answer is 42.", repr(content)
    assert tools == []


def test_parse_delta_content_only(parser_cls, tok):
    reasoning, content, tools = _drive(
        parser_cls,
        tok,
        " to=user<|message|>Just a direct answer.<|eot|>",
    )
    _assert_no_framing(content)
    assert content == "Just a direct answer.", repr(content)
    assert tools == []


def test_parse_delta_tool_call(parser_cls, tok):
    reasoning, content, tools = _drive(
        parser_cls,
        tok,
        " to=self<|message|>I should read the hostname.<|eom|>"
        "<|start|>assistant to=read.read<|message|>"
        '<atem:function_calls>\n<atem:invoke name="read.read">\n'
        '<atem:parameter name="path">/etc/hostname</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>",
    )
    _assert_no_framing(content)
    assert reasoning == "I should read the hostname.", repr(reasoning)
    assert len(tools) == 1, tools
    idx, name, args = tools[0]
    assert idx == 0 and name == "read.read"
    assert json.loads(args) == {"path": "/etc/hostname"}


def test_parse_delta_truncated_cot_no_toolcall(parser_cls, tok):
    # Contemplated invoke inside an unterminated to=self block: no tool call,
    # no framing leak into content, partial reasoning recovered.
    reasoning, content, tools = _drive(
        parser_cls,
        tok,
        " to=self<|message|>Maybe I should call "
        '<atem:function_calls>\n<atem:invoke name="read.read">\n'
        '<atem:parameter name="path">/etc/hostname</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls> but wait",
    )
    _assert_no_framing(content)
    assert tools == [], f"contemplated invoke leaked as tool call: {tools}"
    assert "Maybe I should call" in reasoning, repr(reasoning)


def test_parse_delta_reasoning_suppressed_when_not_requested(parser_cls, tok):
    class _NoReasonReq:
        tools = None
        tool_choice = None
        include_reasoning = False

    reasoning, content, tools = _drive(
        parser_cls,
        tok,
        " to=self<|message|>secret thoughts<|eom|>"
        "<|start|>assistant to=user<|message|>Public answer.<|eot|>",
        req=_NoReasonReq(),
    )
    assert reasoning == "", repr(reasoning)  # suppressed
    assert content == "Public answer.", repr(content)
    _assert_no_framing(content)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize("chunk", [1, 3, 10000])
@pytest.mark.parametrize(
    ("raw", "reasoning", "content"),
    [
        ("<|message|>Think.<|eot|>", "Think.", ""),
        ("to=developer<|message|>internal<|eot|>", "", ""),
        (
            (
                "to=commentary<|message|>Working. to=developer<|message|>internal"
                "<|eom|><|start|>assistant to=user<|message|>Done.<|eot|>"
            ),
            "",
            "Working. Done.",
        ),
    ],
)
def test_parse_delta_channel_boundaries(
    parser_cls, tok, raw, reasoning, content, chunk
):
    assert _drive(parser_cls, tok, raw, chunk=chunk) == (reasoning, content, [])


@pytest.mark.parametrize("chunk", [1, 3, 10000])
def test_parse_delta_commentary_tool_and_answer(parser_cls, tok, chunk):
    raw = (
        "<|message|>Think.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking. <|eom|>"
        "<|start|>assistant to=weather.get<|message|>"
        '<atem:function_calls><atem:invoke name="weather.get">'
        '<atem:parameter name="city">Paris</atem:parameter>'
        "</atem:invoke></atem:function_calls><|eom|>"
        "<|start|>assistant to=self<|message|>Recheck.<|eom|>"
        "<|start|>assistant to=user<|message|>Done.<|eot|>"
    )
    reasoning, content, tools = _drive(parser_cls, tok, raw, chunk=chunk)
    assert reasoning == "Think.Recheck."
    assert content == "Checking. Done."
    assert len(tools) == 1
    assert tools[0][1] == "weather.get"
    assert json.loads(tools[0][2]) == {"city": "Paris"}


_CALL = (
    "<|start|>assistant to=weather.get<|message|>"
    '<atem:function_calls><atem:invoke name="weather.get">'
    '<atem:parameter name="city">Paris</atem:parameter>'
    "</atem:invoke></atem:function_calls><|eom|>"
)
_USER = "<|start|>user<|message|>Weather in Paris?<|eom|>"
_THINK = "<|start|>assistant to=self<|message|>Check it.<|eom|>"


@pytest.mark.parametrize(
    "raw",
    [
        PROMPT,
        _USER * 3 + "<|start|>assistant",  # multi-turn, generation prompt
        _USER + _THINK + "<|start|>assistant to=user<|message|>Sunny",  # assistant last
        _USER + _THINK + _CALL,  # tool call in the current turn: reasoning ended
        _USER + _CALL + "<|start|>tool<|message|>20C<|eom|><|start|>assistant",
        _USER + _CALL + _CALL,  # assistant turns after the last role header
        " to=self<|message|>x<|eom|>" + _CALL,  # output ids: no role header
        "no framing at all",
    ],
)
@pytest.mark.parametrize("glimmer", [False, True])
def test_is_reasoning_end_tail_decode_matches_full_decode(tok, raw, glimmer):
    from vllm.reasoning.muse_glimmer_reasoning_parser import (
        MuseGlimmerReasoningParser,
    )
    from vllm.reasoning.muse_reasoning_parser import MuseReasoningParser

    parser = (MuseGlimmerReasoningParser if glimmer else MuseReasoningParser)(tok)
    ids = tok.encode(raw, add_special_tokens=False)
    full = tok.decode(ids)
    assert full.endswith(parser._decode_scoped_tail(ids))
    remainder = parser._tool_channel_remainder(full)
    old = "<atem:function_calls>" in remainder or "<atem:invoke" in remainder
    assert parser.is_reasoning_end(ids) == old


@pytest.mark.skipif(
    not os.path.isfile(os.environ.get("MUSE_PROMPT_BODY", "")),
    reason="set MUSE_PROMPT_BODY to a chat request JSON (e.g. a long AgentX turn)",
)
@pytest.mark.parametrize("glimmer", [False, True])
def test_is_reasoning_end_tail_decode_real_prompt(tok, glimmer):
    from vllm.reasoning.muse_glimmer_reasoning_parser import (
        MuseGlimmerReasoningParser,
    )
    from vllm.reasoning.muse_reasoning_parser import MuseReasoningParser

    with open(os.environ["MUSE_PROMPT_BODY"]) as f:
        messages = json.load(f)["messages"]
    parser = (MuseGlimmerReasoningParser if glimmer else MuseReasoningParser)(tok)
    for cut in (len(messages), 3, 2, 1):  # whole request, short prefixes
        for gen in (True, False):
            text = tok.apply_chat_template(
                messages[:cut], tokenize=False, add_generation_prompt=gen
            )
            ids = tok.encode(text, add_special_tokens=False)
            full = tok.decode(ids)
            assert full.endswith(parser._decode_scoped_tail(ids))
            remainder = parser._tool_channel_remainder(full)
            old = "<atem:function_calls>" in remainder or "<atem:invoke" in remainder
            assert parser.is_reasoning_end(ids) == old
