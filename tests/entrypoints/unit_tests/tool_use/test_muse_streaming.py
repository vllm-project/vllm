#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Incremental streaming tests for the Muse ATEM tool parser.

The stock parser surfaced a tool call only when its whole invoke block was
closed, so clients saw the name and all parameters arrive in one delta after
a silent gap. The patched parser streams the name once the invoke open tag
is complete, string-only parameters as escaped JSON-string fragments, and
other parameters once complete -- the same behaviour the Rust frontend
implemented in #68766. These tests pin the invariant that makes that safe:
streamed fragments always concatenate to exactly what the buffered path
produces, at every chunking of the turn.

Run with:  pytest tests/entrypoints/unit_tests/tool_use/test_muse_streaming.py
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
import regex as re

import vllm.tool_parsers.muse_tool_parser as M
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionToolsParam
from vllm.entrypoints.openai.responses.streaming_events import split_delta
from vllm.tool_parsers.muse_glimmer_tool_parser import MuseGlimmerToolParser
from vllm.tool_parsers.muse_tool_parser import MuseToolParser

print(f"parser file: {M.__file__}")
print(f"has patched scanner: {hasattr(M.MuseToolParser, '_scan_stream_invokes')}")

# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

TOOL_SPECS = [
    (
        "get_weather",
        {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "units": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city"],
        },
    ),
    (
        "write_file",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "indent": {"type": "integer"},
            },
            "required": ["path", "content"],
        },
    ),
    (
        "run_query",
        {
            "type": "object",
            "properties": {
                "sql": {"type": "string"},
                "limit": {"type": "integer"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "meta": {"type": "object"},
                "notes": {"type": ["string", "null"]},
            },
            "required": ["sql"],
        },
    ),
]

# Pydantic tool objects: these are what the real API produces, and they are
# REQUIRED to make parameter_types() see the schemas (raw dict tools are
# skipped by the schema walker, which silently disables string streaming).
TOOLS = [
    ChatCompletionToolsParam(type="function", function={"name": n, "parameters": p})
    for n, p in TOOL_SPECS
]
# Raw dict tools: schema-less path (everything buffered until complete).
TOOLS_DICT = [
    {"type": "function", "function": {"name": n, "parameters": p}}
    for n, p in TOOL_SPECS
]


def make_request(tools=None):
    return SimpleNamespace(tools=tools or TOOLS, tool_choice="auto")


def invoke(
    tool: str, params: list[tuple[str, str]], omit_last_close: bool = False
) -> str:
    s = f'<atem:invoke name="{tool}">'
    for i, (k, v) in enumerate(params):
        if i < len(params) - 1 or not omit_last_close:
            s += f'\n<atem:parameter name="{k}">{v}</atem:parameter>'
        else:
            s += f'\n<atem:parameter name="{k}">{v}'
    s += "\n"
    s += "</atem:invoke>"
    return s


def tool_msg(tool: str, body: str) -> str:
    return (
        f"<|start|>assistant to={tool}<|message|>\n"
        f"<atem:function_calls>\n{body}\n</atem:function_calls><|eom|>"
    )


def self_msg(body: str) -> str:
    return f" to=self<|message|>{body}<|eom|><|start|>assistant"


def user_msg(body: str) -> str:
    return f"<|start|>assistant to=user<|message|>{body}<|eot|>"


TURN_SINGLE = (
    self_msg("The user wants the weather. I need city, and maybe days.")
    + tool_msg(
        "get_weather",
        invoke("get_weather", [("city", "Paris"), ("days", "3"), ("units", "c")]),
    )
    + user_msg("The weather in Paris for the next 3 days is in your inbox.")
)

TURN_MULTI = (
    self_msg("Two lookups: weather and a database check.")
    + tool_msg("get_weather", invoke("get_weather", [("city", "Rome")]))
    + self_msg("Now the database.")
    + tool_msg("run_query", invoke("run_query", [("sql", "SELECT 1"), ("limit", "10")]))
    + user_msg("Done.")
)

TURN_TRICKY = (
    self_msg("Writing a file.")
    + tool_msg(
        "write_file",
        invoke(
            "write_file",
            [
                ("path", "/tmp/doc.md"),
                (
                    "content",
                    (
                        'line1 with "quotes" and \\ backslash\nline2\n'
                        'embedded <atem:invoke name="fake"> must stay value text\n'
                        "unicode: café / 東京 / emoji 🚀"
                    ),
                ),
                ("indent", "2"),
            ],
        ),
    )
    + user_msg("Saved.")
)

# Final parameter's close tag omitted; the invoke close terminates it, with
# the one separating newline dropped (recovery rule).
TURN_UNCLOSED_PARAM = (
    self_msg("One call.")
    + tool_msg(
        "get_weather", invoke("get_weather", [("city", "Oslo")], omit_last_close=True)
    )
    + user_msg("Ok.")
)

# Invoke never closed: truncated generation. Streaming may emit the partial
# call; the buffered path returns no call. No crash, no framing leak.
TURN_TRUNCATED_INVOKE = (
    self_msg("Truncated.")
    + "<|start|>assistant to=get_weather<|message|>\n<atem:function_calls>\n"
    + '<atem:invoke name="get_weather">\n<atem:parameter name="city">Par'
)

# Duplicate parameter key: both members land in the streamed JSON; the
# parsed value takes the last one, matching the buffered dict (last wins).
TURN_DUP_KEY = (
    self_msg("Duplicate key.")
    + tool_msg(
        "get_weather", invoke("get_weather", [("city", "Lisbon"), ("city", "Madrid")])
    )
    + user_msg("Ok.")
)

# String-typed parameter whose raw value looks like a JSON number:
# stays a string in BOTH paths (schema says string).
TURN_STRING_NUMBER = (
    self_msg("Postal code.")
    + tool_msg("get_weather", invoke("get_weather", [("city", "12345")]))
    + user_msg("Ok.")
)

# String value ending with a separator newline before an unclosed parameter
# at the invoke close: the newline must be dropped, not streamed.
TURN_TRAILING_NL = (
    self_msg("Trailing newline.")
    + tool_msg(
        "get_weather",
        (
            '<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">Vilnius\n</atem:invoke>'
        ),
    )
    + user_msg("Ok.")
)

# ATEM echoed inside reasoning and answer channels: must NOT be parsed.
TURN_ECHOED = (
    self_msg('The docs say to write <atem:invoke name="get_weather"> by hand.')
    + tool_msg("get_weather", invoke("get_weather", [("city", "Helsinki")]))
    + user_msg('As shown earlier, <atem:invoke name="run_query"> is the tag to use.')
)

# Real pipeline shape: the tool phase starts at the tool channel header
# (the reasoning prefix is consumed by the reasoning parser pre-handoff).
HANDOFF_SINGLE = (
    " to=get_weather<|message|>\n"
    f"<atem:function_calls>\n"
    f"{invoke('get_weather', [('city', 'Paris'), ('days', '3')])}\n"
    "</atem:function_calls><|eom|>" + user_msg("Ok.")
)

# --------------------------------------------------------------------------
# harness
# --------------------------------------------------------------------------

# Channel framing that must never reach a client delta. ATEM elements are
# legitimate model text inside values/reasoning/answers and are NOT leaks --
# EXCEPT a complete close tag, which by definition terminates a value and so
# can never be value text (this is the production regression the holdback
# for partial close tags protects against).
MARKUP = re.compile(
    r"<\|(?:start|message|eom|eot)\|>|to=(?:self|user|get_weather|run_query|write_file)(?=<)"
)
CLOSE_TAGS = ("</atem:parameter>", "</atem:invoke>")


class Results:
    def __init__(self) -> None:
        self.args: dict[int, str] = {}
        self.names: list[tuple[int, str]] = []  # (index, name) first-seen
        self.content = ""
        self.reasoning = ""
        self.leaks: list[str] = []


def args_equal(streamed: str, buffered: str) -> bool:
    if streamed == buffered:
        return True
    try:
        return json.loads(streamed) == json.loads(buffered)
    except Exception:
        return False


def run_stream(parser, full: str, request, cuts: list[int]) -> Results:
    """Feed the cumulative prefixes; collect what the client would see."""
    r = Results()
    prev = ""
    for cut in cuts:
        curr = full[:cut]
        msg = parser.extract_tool_calls_streaming(
            prev, curr, curr[len(prev) :], [], [], [], request
        )
        prev = curr
        if msg is None:
            continue
        if msg.content:
            r.content += msg.content
            if MARKUP.search(msg.content):
                r.leaks.append(f"content@{cut}: {msg.content!r}")
        if msg.reasoning:
            r.reasoning += msg.reasoning
        for tc in msg.tool_calls or []:
            idx = tc.index
            fn = tc.function
            if fn is None:
                continue
            if fn.name:
                r.names.append((idx, fn.name))
            if fn.arguments:
                if MARKUP.search(fn.arguments):
                    r.leaks.append(f"args@{cut}: {fn.arguments!r}")
                for close in CLOSE_TAGS:
                    if close in fn.arguments:
                        r.leaks.append(f"close-tag-in-args@{cut}: {fn.arguments!r}")
                r.args[idx] = r.args.get(idx, "") + fn.arguments
    return r


def check_turn(
    label: str, parser_cls, turn: str, exhaustive: bool, tools=None
) -> tuple[int, int]:
    tools = tools or TOOLS
    request = make_request(tools)
    buffered = parser_cls(object(), tools).extract_tool_calls(turn, request)
    buf_calls = [
        (tc.function.name, tc.function.arguments) for tc in buffered.tool_calls
    ]
    buf_content = buffered.content or ""

    n = len(turn)
    cuts = (
        [[c, n] for c in range(1, n + 1)]
        if exhaustive
        else [[c, n] for c in range(1, n, 3)] + [[n]]
    )
    for cut_spec in cuts:
        r = run_stream(parser_cls(object(), tools), turn, request, cut_spec)
        if r.leaks:
            raise AssertionError(
                f"[{label}] cut={cut_spec} framing leak: {r.leaks[:3]}"
            )
        streamed = [(name, r.args.get(idx, "")) for idx, name in r.names]
        ok = True
        if len(streamed) != len(buf_calls):
            ok = False
        else:
            for (sn, sa), (bn, ba) in zip(streamed, buf_calls):
                if sn != bn or not args_equal(sa, ba):
                    ok = False
                    break
        if not ok:
            raise AssertionError(
                f"[{label}] cut={cut_spec}\n  streamed={streamed}\n"
                f"  buffered={buf_calls}"
            )
        if r.content != buf_content:
            raise AssertionError(
                f"[{label}] cut={cut_spec} content mismatch:\n"
                f"  streamed={r.content!r}\n  buffered={buf_content!r}"
            )
    return len(cuts), len(cuts)


def char_sweep(label: str, parser_cls, turn: str, tools=None) -> None:
    tools = tools or TOOLS
    request = make_request(tools)
    buffered = parser_cls(object(), tools).extract_tool_calls(turn, request)
    buf_calls = [
        (tc.function.name, tc.function.arguments) for tc in buffered.tool_calls
    ]
    r = run_stream(
        parser_cls(object(), tools), turn, request, list(range(1, len(turn) + 1))
    )
    if r.leaks:
        raise AssertionError(f"[{label}] char-sweep leak: {r.leaks[:3]}")
    streamed = [(name, r.args.get(idx, "")) for idx, name in r.names]
    ok = len(streamed) == len(buf_calls) and all(
        sn == bn and args_equal(sa, ba)
        for (sn, sa), (bn, ba) in zip(streamed, buf_calls)
    )
    if not ok:
        raise AssertionError(
            f"[{label}] char-sweep mismatch:\n  streamed={streamed}\n"
            f"  buffered={buf_calls}"
        )


def name_before_args(label: str, parser_cls, turn: str) -> None:
    """The tool name must arrive in a delta WITHOUT the full argument object."""
    request = make_request()
    parser = parser_cls(object(), TOOLS)
    prev = ""
    saw_name_only = False
    for cut in range(1, len(turn) + 1):
        curr = turn[:cut]
        msg = parser.extract_tool_calls_streaming(
            prev, curr, curr[len(prev) :], [], [], [], request
        )
        prev = curr
        if msg is None:
            continue
        for tc in msg.tool_calls or []:
            fn = tc.function
            if fn is None or not fn.name:
                continue
            if fn.arguments and len(fn.arguments) > 40:
                raise AssertionError(
                    f"[{label}] name arrived with the full payload: {fn.arguments!r}"
                )
            if not fn.arguments:
                saw_name_only = True
    if not saw_name_only:
        raise AssertionError(f"[{label}] never saw a name-only delta")


def mid_close_tag_regression(label: str, parser_cls, turn: str) -> None:
    """The production regression: the delta boundary lands INSIDE the
    parameter close tag (or the invoke close tag) while a string value is
    open. The partial close must be held back, never streamed as value.
    """
    for tag in ("</atem:parameter>", "</atem:invoke>"):
        i = turn.find(tag)
        if i == -1:
            continue
        for cut in range(i, i + len(tag)):
            r = run_stream(
                parser_cls(object(), TOOLS), turn, make_request(), [cut, len(turn)]
            )
            if r.leaks:
                raise AssertionError(
                    f"[{label}] mid-{tag[:8]}... cut={cut}: {r.leaks[:3]}"
                )
            buffered = parser_cls(object(), TOOLS).extract_tool_calls(
                turn, make_request()
            )
            streamed = [(name, r.args.get(idx, "")) for idx, name in r.names]
            buf_calls = [
                (tc.function.name, tc.function.arguments) for tc in buffered.tool_calls
            ]
            ok = len(streamed) == len(buf_calls) and all(
                sn == bn and args_equal(sa, ba)
                for (sn, sa), (bn, ba) in zip(streamed, buf_calls)
            )
            if not ok:
                raise AssertionError(
                    f"[{label}] mid-close cut={cut}\n  streamed={streamed}\n"
                    f"  buffered={buf_calls}"
                )


def scoping(label: str, parser_cls, turn: str) -> None:
    """ATEM echoed in reasoning/answer channels is never parsed as a call."""
    request = make_request()
    buffered = parser_cls(object(), TOOLS).extract_tool_calls(turn, request)
    buf_names = [tc.function.name for tc in buffered.tool_calls]
    r = run_stream(parser_cls(object(), TOOLS), turn, request, [len(turn)])
    if r.leaks:
        raise AssertionError(f"[{label}] scope leak: {r.leaks[:3]}")
    stream_names = [n for _, n in r.names]
    if stream_names != buf_names:
        raise AssertionError(f"[{label}] scope names: {stream_names} != {buf_names}")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# pytest entry points (the helpers above are the implementation)
# --------------------------------------------------------------------------

CLASSES = [MuseToolParser, MuseGlimmerToolParser]
TURNS = [
    ("single", TURN_SINGLE, True),
    ("multi", TURN_MULTI, True),
    ("tricky", TURN_TRICKY, False),
    ("unclosed-param", TURN_UNCLOSED_PARAM, True),
    ("dup-key", TURN_DUP_KEY, True),
    ("string-number", TURN_STRING_NUMBER, True),
    ("trailing-nl", TURN_TRAILING_NL, True),
    ("echoed", TURN_ECHOED, True),
    ("handoff", HANDOFF_SINGLE, True),
]


@pytest.mark.parametrize("parser_cls", CLASSES, ids=["muse", "muse_glimmer"])
@pytest.mark.parametrize("label,turn,exhaustive", TURNS, ids=[t[0] for t in TURNS])
def test_streamed_matches_buffered_at_every_cut(parser_cls, label, turn, exhaustive):
    check_turn(f"{parser_cls.__name__}/{label}", parser_cls, turn, exhaustive)


@pytest.mark.parametrize("parser_cls", CLASSES, ids=["muse", "muse_glimmer"])
@pytest.mark.parametrize(
    "label,turn", [(t[0], t[1]) for t in TURNS], ids=[t[0] for t in TURNS]
)
def test_char_by_char_stream(parser_cls, label, turn):
    char_sweep(f"{parser_cls.__name__}/{label}", parser_cls, turn)


@pytest.mark.parametrize("parser_cls", CLASSES, ids=["muse", "muse_glimmer"])
@pytest.mark.parametrize(
    "label,turn", [(t[0], t[1]) for t in TURNS], ids=[t[0] for t in TURNS]
)
def test_channel_scoping(parser_cls, label, turn):
    scoping(f"{parser_cls.__name__}/{label}", parser_cls, turn)


@pytest.mark.parametrize("parser_cls", CLASSES, ids=["muse", "muse_glimmer"])
@pytest.mark.parametrize(
    "label,turn", [(t[0], t[1]) for t in TURNS], ids=[t[0] for t in TURNS]
)
def test_mid_close_tag_cuts(parser_cls, label, turn):
    # The delta boundary lands inside a parameter or invoke close tag while a
    # string value is open; the partial close tag must be held back, never
    # streamed as value text (the production regression this guards).
    mid_close_tag_regression(f"{parser_cls.__name__}/{label}", parser_cls, turn)


@pytest.mark.parametrize("parser_cls", CLASSES, ids=["muse", "muse_glimmer"])
def test_truncated_invoke_does_not_crash(parser_cls):
    r = run_stream(
        parser_cls(object(), TOOLS),
        TURN_TRUNCATED_INVOKE,
        make_request(TOOLS),
        [len(TURN_TRUNCATED_INVOKE)],
    )
    assert not r.leaks


@pytest.mark.parametrize("parser_cls", CLASSES, ids=["muse", "muse_glimmer"])
@pytest.mark.parametrize(
    "label,turn",
    [
        (TURNS[0][0], TURNS[0][1]),
        (TURNS[1][0], TURNS[1][1]),
        (TURNS[3][0], TURNS[3][1]),
    ],
    ids=["single", "multi", "unclosed-param"],
)
def test_schema_less_dict_tools(parser_cls, label, turn):
    # Raw dict tools are skipped by the schema walker, so every parameter
    # buffers until complete; results must still match the buffered path.
    check_turn(
        f"{parser_cls.__name__}/{label}/dict", parser_cls, turn, False, tools=TOOLS_DICT
    )


@pytest.mark.parametrize(
    "label,turn", [(t[0], t[1]) for t in TURNS], ids=[t[0] for t in TURNS]
)
def test_name_arrives_before_argument_text(label, turn):
    name_before_args(f"muse_glimmer/{label}", MuseGlimmerToolParser, turn)


TURN_QUOTED_STRING = (
    self_msg("Quoted city.")
    + tool_msg("get_weather", invoke("get_weather", [("city", '"Paris"')]))
    + user_msg("Ok.")
)


@pytest.mark.parametrize("parser_cls", CLASSES, ids=["muse", "muse_glimmer"])
def test_quoted_string_keeps_each_parsers_semantics(parser_cls):
    """A JSON-encoded string value: Muse preserves the raw text (quotes
    included), Glimmer legacy-decodes it -- in both buffered and streamed
    paths. Streaming must not silently change the buffered semantics."""
    request = make_request()
    buffered = parser_cls(object(), TOOLS).extract_tool_calls(
        TURN_QUOTED_STRING, request
    )
    assert len(buffered.tool_calls) == 1
    expected = json.loads(buffered.tool_calls[0].function.arguments)
    if parser_cls is MuseToolParser:
        assert expected == {"city": '"Paris"'}
    else:
        assert expected == {"city": "Paris"}
    char_sweep(f"{parser_cls.__name__}/quoted-string", parser_cls, TURN_QUOTED_STRING)


@pytest.mark.parametrize("parser_cls", CLASSES, ids=["muse", "muse_glimmer"])
def test_compound_tool_close_and_reply_emits_together(parser_cls):
    """A chunk carrying both the closing `}` of an active call and the
    start of the `to=user` reply emits both in one DeltaMessage. Ordering
    for Responses is split_delta's job (continuation before content), not
    the parser's: deferring the content would lose it if this chunk were
    the last one."""
    turn = TURN_SINGLE
    request = make_request()
    buffered = parser_cls(object(), TOOLS).extract_tool_calls(turn, request)
    parser = parser_cls(object(), TOOLS)

    def feed(prev, curr):
        return parser.extract_tool_calls_streaming(
            prev, curr, curr[len(prev) :], [], [], [], request
        )

    first_cut = (
        turn.find('<atem:parameter name="city">')
        + len('<atem:parameter name="city">')
        + 2
    )
    first = feed("", turn[:first_cut])
    assert first is not None and first.tool_calls
    eot_at = turn.find("< |eot|>")
    compound = feed(turn[:first_cut], turn[:eot_at])
    assert compound is not None and compound.tool_calls
    assert compound.content == (buffered.content or "")
    assert any(
        (tc.function.arguments or "").endswith("}") for tc in compound.tool_calls
    )
    parts = split_delta(compound)
    assert len(parts) == 2
    assert parts[0].tool_calls and not parts[0].content
    assert parts[1].content == compound.content and not parts[1].tool_calls
    # Nothing left to flush: the closing marker adds no new content.
    assert feed(turn[:eot_at], turn) is None


@pytest.mark.parametrize("parser_cls", CLASSES, ids=["muse", "muse_glimmer"])
def test_compound_final_open_reply_content_not_lost(parser_cls):
    """If the compound chunk is the last delta and the reply has no
    `eot` yet (truncation/abort), the content must still be emitted: the
    parser has no finished/flush hook to recover deferred content."""
    turn = TURN_SINGLE
    request = make_request()
    buffered = parser_cls(object(), TOOLS).extract_tool_calls(turn, request)
    parser = parser_cls(object(), TOOLS)

    def feed(prev, curr):
        return parser.extract_tool_calls_streaming(
            prev, curr, curr[len(prev) :], [], [], [], request
        )

    first_cut = (
        turn.find('<atem:parameter name="city">')
        + len('<atem:parameter name="city">')
        + 2
    )
    assert feed("", turn[:first_cut]) is not None
    final = feed(turn[:first_cut], turn[: turn.find("< |eot|>")])
    assert final is not None and final.tool_calls
    assert final.content == (buffered.content or "")


def test_completed_param_decoded_once(monkeypatch):
    """A completed array parameter must be decoded once, not on every
    subsequent delta while a following string parameter streams."""
    turn = (
        self_msg("Query.")
        + tool_msg(
            "run_query",
            invoke(
                "run_query",
                [("tags", '["a", "b"]'), ("sql", "SELECT " + "x" * 200)],
            ),
        )
        + user_msg("Done.")
    )
    original_loads = json.loads
    decodes = 0

    def counting_loads(value, *args, **kwargs):
        nonlocal decodes
        if value == '["a", "b"]':
            decodes += 1
        return original_loads(value, *args, **kwargs)

    monkeypatch.setattr(json, "loads", counting_loads)
    result = run_stream(
        MuseToolParser(object(), TOOLS),
        turn,
        make_request(),
        list(range(1, len(turn) + 1, 4)) + [len(turn)],
    )
    assert decodes == 1, decodes
    assert json.loads(result.args[0]) == {
        "tags": ["a", "b"],
        "sql": "SELECT " + "x" * 200,
    }


if __name__ == "__main__":
    # Standalone runner (kept for local use without pytest):
    #   python3 test_streaming.py [muse|muse_glimmer|both] [--baseline]
    sys.exit(pytest.main([__file__, "-q", "--no-header", "-p", "no:cacheprovider"]))
