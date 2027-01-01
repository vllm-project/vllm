# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Streamed Kimi K3 tool-call arguments: an object, array, number or boolean
must reach the client in small deltas as it is generated, and concatenated
they must equal the arguments of a non-streamed request."""

import json

import pytest

from vllm.tool_parsers.kimi_k3_tool_parser import (
    KimiK3ToolParser,
    _JSONStreamNormalizer,
)

OPEN, CLOSE, SEP = "<|open|>", "<|close|>", "<|sep|>"
TOOLS_OPEN, TOOLS_CLOSE = f"{OPEN}tools{SEP}", f"{CLOSE}tools{SEP}"
ARGS_CLOSE, CALL_CLOSE = f"{CLOSE}argument{SEP}", f"{CLOSE}call{SEP}"


class _DummyTokenizer:
    def get_vocab(self):
        return {}

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def argument(key, type_, raw):
    return f'{OPEN}argument key="{key}" type="{type_}"{SEP}' + raw + ARGS_CLOSE


def call(tool, index, args):
    return (
        f'{OPEN}call tool="{tool}" index="{index}"{SEP}'
        + "".join(argument(*arg) for arg in args)
        + CALL_CLOSE
    )


def streamed_calls(text, piece, end=None):
    """Feed `text` in pieces of `piece` characters; return the calls by index.

    Each entry has the call id, name, the argument text as served and the
    size of every argument delta after the first.
    """
    parser = KimiK3ToolParser(_DummyTokenizer())
    end = len(text) if end is None else end
    served, previous = {}, ""
    for stop in range(piece, end + piece, piece):
        current = text[: min(stop, end)]
        if len(current) <= len(previous):
            break
        delta = parser.extract_tool_calls_streaming(
            previous, current, current[len(previous) :], [], [], [], None
        )
        previous = current
        for tool_call in (delta.tool_calls if delta else None) or []:
            entry = served.setdefault(
                tool_call.index, {"id": None, "name": None, "args": "", "sizes": []}
            )
            function = tool_call.function
            if tool_call.id:
                assert entry["id"] is None, "a call is announced once"
                entry["id"], entry["name"] = tool_call.id, function.name
            arguments = (function.arguments if function else "") or ""
            if entry["args"]:
                entry["sizes"].append(len(arguments))
            entry["args"] += arguments
    return served


def non_streamed_calls(text):
    extracted = KimiK3ToolParser(_DummyTokenizer()).extract_tool_calls(text, None)
    assert extracted.tools_called
    return [(tc.function.name, tc.function.arguments) for tc in extracted.tool_calls]


LONG = "The quick brown fox jumps over the lazy dog. " * 70  # ~3,200 characters
NESTED = {
    "summary": LONG,
    "details": {
        "body": LONG + ' with "quotes", a backslash \\ and a\nnewline',
        "tags": ["a", "b", "café"],
    },
    "score": 0.75,
    "ok": True,
    "nothing": None,
}
DEEP = [
    {"id": i, "text": LONG, "flags": [True, False], "meta": {"n": i}} for i in range(12)
]


@pytest.mark.parametrize("piece", [1, 2, 3, 7, 10**6])
@pytest.mark.parametrize("indent", [None, 2])
@pytest.mark.parametrize("ensure_ascii", [False, True])
def test_normalizer_matches_json_dumps(piece, indent, ensure_ascii):
    for doc in (
        NESTED,
        DEEP,
        {"k": "v" * 50},
        [],
        12.5,
        {"esc": 'é\U0001f600\b\f\n\r\t"\\/'},
        "plain",
    ):
        raw = json.dumps(doc, indent=indent, ensure_ascii=ensure_ascii)
        normalizer, pieces = _JSONStreamNormalizer(), []
        for i in range(0, len(raw), piece):
            pieces += normalizer.feed(raw[i : i + piece])
        pieces += normalizer.close()

        assert not normalizer.error
        assert "".join(pieces) == json.dumps(json.loads(raw), ensure_ascii=False)


def test_normalizer_holds_a_number_until_it_is_complete():
    normalizer = _JSONStreamNormalizer()
    assert "".join(normalizer.feed('{"n": 12')) == '{"n": '  # 12 may still grow

    assert normalizer.feed(".5") == []
    assert normalizer.close() == ["12.5", "}"]


@pytest.mark.parametrize("piece", [3, 5, 11])
def test_nested_object_streams_in_small_deltas(piece):
    args = json.dumps(NESTED, ensure_ascii=False)
    text = TOOLS_OPEN + call("search", 0, [("query", "object", args)]) + TOOLS_CLOSE
    served = streamed_calls(text, piece)

    assert served[0]["name"] == "search"
    assert served[0]["args"] == non_streamed_calls(text)[0][1]
    # Many small deltas instead of one buffered chunk: each stays within the
    # fed piece plus the longest key (the key travels with the first piece of
    # its value) and some room for separators and escapes.
    sizes = served[0]["sizes"]
    assert len(sizes) > len(args) // (piece + 4)
    assert max(sizes) <= piece + len('"summary": ') + 6


@pytest.mark.parametrize("piece", [1, 4, 9, 23])
def test_streamed_arguments_match_non_streamed(piece):
    doc = {
        "a": {
            "b": [
                "x" * 500,
                {
                    "c": 'quote " backslash \\ slash / é \U0001f600 \ud83d lone',
                    "d": "\n\t\r\b\f",
                },
            ]
        },
        "e": 1.0,
        "f": -0.0,
        "g": 10000000000000000000000,
    }
    text = (
        TOOLS_OPEN
        + call("f", 0, [("data", "object", json.dumps(doc)), ("s", "string", 'raw "')])
        + TOOLS_CLOSE
    )

    served = streamed_calls(text, piece)

    assert served[0]["args"] == non_streamed_calls(text)[0][1]


def test_typed_scalars_and_values_that_are_not_json_match_non_streamed():
    args = [
        ("n", "number", "12.5"),
        ("i", "number", "-3"),
        ("b", "boolean", "true"),
        ("z", "null", "null"),
        ("l", "array", "[1, 2, 3]"),
        ("o", "object", "{}"),
        ("e", "object", ""),
        ("bad", "number", "twelve"),
        ("alsobad", "array", "not json"),
    ]
    text = TOOLS_OPEN + call("scalars", 0, args) + TOOLS_CLOSE

    served = streamed_calls(text, 3)

    assert served[0]["args"] == non_streamed_calls(text)[0][1]
    assert json.loads(served[0]["args"]) == {
        "n": 12.5,
        "i": -3,
        "b": True,
        "z": None,
        "l": [1, 2, 3],
        "o": {},
        "e": "",
        "bad": "twelve",
        "alsobad": "not json",
    }


def test_number_is_sent_once_it_is_complete():
    text = TOOLS_OPEN + call("n", 0, [("v", "number", "12.5")]) + TOOLS_CLOSE

    # The text ends with "12": it may still grow, so only "{" was served.
    at_int = text.index("12.5") + 2
    assert streamed_calls(text, 2, end=at_int)[0]["args"] == "{"

    at_closed = at_int + 3 + len(ARGS_CLOSE)
    assert streamed_calls(text, 2, end=at_closed)[0]["args"] == '{"v": 12.5'


@pytest.mark.parametrize("piece", [2, 5, 13])
def test_several_calls_match_non_streamed(piece):
    text = TOOLS_OPEN
    text += call(
        "first",
        0,
        [
            ("opts", "object", '{"filters": {"tags": ["a", "b"], "limit": 10}}'),
        ],
    )
    text += call("second", 1, [("rows", "array", json.dumps(DEEP[:3]))])
    text += call("third", 2, [("q", "string", "x")])
    text += TOOLS_CLOSE

    served = streamed_calls(text, piece)

    assert [served[i]["name"] for i in range(3)] == ["first", "second", "third"]
    assert len({served[i]["id"] for i in range(3)}) == 3
    for i, (_, args) in enumerate(non_streamed_calls(text)):
        assert served[i]["args"] == args


def test_argument_cut_short_leaves_valid_json():
    arg = f'{OPEN}argument key="opts" type="object"{SEP}' + '{"a": [1, 2, {"b": "text'
    truncated_call = TOOLS_OPEN + f'{OPEN}call tool="t" index="0"{SEP}' + arg
    for text in (
        truncated_call + CALL_CLOSE + TOOLS_CLOSE,  # the call closes first
        truncated_call + TOOLS_CLOSE,  # the channel closes first
    ):
        served = json.loads(streamed_calls(text, 4)[0]["args"])

        assert served == {"opts": {"a": [1, 2, {"b": "text"}]}}

    # Nothing was served when the call closed: the empty object is sent as
    # an empty string, as in the non-streaming path.
    empty = TOOLS_OPEN + f'{OPEN}call tool="t" index="0"{SEP}'
    empty += f'{OPEN}argument key="opts" type="object"{SEP}' + CALL_CLOSE + TOOLS_CLOSE
    assert streamed_calls(empty, 4)[0]["args"] == "{}"
