# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import regex as re

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.sampling_params import StructuredOutputsParams
from vllm.tool_parsers.hy_v4_tool_parser import HYV4ToolParser
from vllm.tool_parsers.structural_tag_registry import get_model_structural_tag


class _StubTokenizer:
    def __init__(self, suffix):
        self.vocab = {
            f"<{closing}{name}{suffix}>": i
            for i, (name, closing) in enumerate(
                (name, closing)
                for name in ("tool_calls", "tool_call", "arg_key", "arg_value")
                for closing in ("", "/")
            )
        }
        self.pattern = "|".join(map(re.escape, self.vocab)) + r"|[\s\S]"

    def get_vocab(self):
        return self.vocab

    def pieces(self, text):
        return re.findall(self.pattern, text)

    def encode(self, text):
        return [
            self.vocab[piece] if piece in self.vocab else 256 + ord(piece)
            for piece in self.pieces(text)
        ]


@pytest.fixture(params=["", ":6124c78e"], ids=["unsuffixed", "suffixed"])
def suffix(request):
    return request.param


def _tool_call(arguments, suffix):
    pairs = "".join(
        f"<arg_key{suffix}>{key}</arg_key{suffix}>"
        f"<arg_value{suffix}>{value}</arg_value{suffix}>"
        for key, value in arguments
    )
    return f"<tool_call{suffix}>record{pairs}</tool_call{suffix}>"


def _assert_streaming_matches(properties, calls, expected, suffix, chunking):
    tokenizer = _StubTokenizer(suffix)
    request = ChatCompletionRequest(
        model="test-model",
        messages=[],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "record",
                    "parameters": {"type": "object", "properties": properties},
                },
            }
        ],
    )
    parser = HYV4ToolParser(tokenizer, tools=request.tools)
    output = (
        f"<tool_calls{suffix}>"
        + "".join(_tool_call(call, suffix) for call in calls)
        + f"</tool_calls{suffix}>"
    )
    non_streaming = parser.extract_tool_calls(output, request)
    assert non_streaming.tools_called
    assert [json.loads(tc.function.arguments) for tc in non_streaming.tool_calls] == (
        expected
    )
    final_json = [tc.function.arguments for tc in non_streaming.tool_calls]

    if chunking == "whole":
        chunks = [output]
    elif chunking == "tokens":
        chunks = tokenizer.pieces(output)
    else:
        # Guided decoding can split even the structural markers across deltas.
        request.tool_choice = "required"
        tag = get_model_structural_tag(
            "hy_v4", request.tools, "required", False, token_suffix=suffix
        )
        assert tag is not None
        request.structured_outputs = StructuredOutputsParams(
            structural_tag=tag.model_dump_json()
        )
        chunks = list(output)

    arguments = [""] * len(calls)
    names = []
    previous_text = ""
    previous_ids: list[int] = []
    for chunk in chunks:
        delta_ids = tokenizer.encode(chunk)
        current_ids = previous_ids + delta_ids
        current_text = previous_text + chunk
        delta = parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            chunk,
            previous_ids,
            current_ids,
            delta_ids,
            request,
        )
        previous_text, previous_ids = current_text, current_ids
        if delta is None:
            continue
        assert not delta.content
        for tc in delta.tool_calls or []:
            assert tc.function is not None
            if tc.function.name is not None:
                names.append((tc.index, tc.function.name))
            arguments[tc.index] += tc.function.arguments or ""
            # A client cannot retract a prefix already sent on the wire.
            assert final_json[tc.index].startswith(arguments[tc.index])

    assert names == [(i, "record") for i in range(len(calls))]
    assert arguments == final_json
    assert [json.loads(args) for args in arguments] == expected
    assert parser.prev_tool_call_arr == [
        {"name": "record", "arguments": args} for args in expected
    ]
    assert parser.streamed_args_for_tool == final_json


@pytest.mark.parametrize("chunking", ["whole", "tokens", "characters"])
@pytest.mark.parametrize("key", [" count ", "\tcount\n", " \t "])
@pytest.mark.parametrize(
    ("value_type", "raw", "value"),
    [
        ("string", '  a"b\\c  ', '  a"b\\c  '),
        ("integer", "7", 7),
        ("number", "1.5", 1.5),
        ("boolean", "true", True),
        ("array", "[1, 2]", [1, 2]),
        ("object", '{"x": 1}', {"x": 1}),
        ("null", "null", None),
    ],
)
def test_whitespace_argument_name_preserves_value_type(
    suffix, chunking, key, value_type, raw, value
):
    _assert_streaming_matches(
        {key: {"type": value_type}}, [[(key, raw)]], [{key: value}], suffix, chunking
    )


@pytest.mark.parametrize("chunking", ["whole", "tokens", "characters"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("padded_type", ["integer", "string"])
def test_whitespace_distinguishes_argument_names(
    suffix, chunking, reverse, padded_type
):
    properties = {
        "count": {"type": "string" if padded_type == "integer" else "integer"},
        " count ": {"type": padded_type},
    }
    pairs = [("count", "2"), (" count ", "7")]
    values = ["2", 7] if padded_type == "integer" else [2, "7"]
    if reverse:
        pairs.reverse()
        values.reverse()
    expected = {key: value for (key, _), value in zip(pairs, values)}
    _assert_streaming_matches(properties, [pairs], [expected], suffix, chunking)


@pytest.mark.parametrize("chunking", ["whole", "tokens", "characters"])
def test_whitespace_argument_state_resets_between_calls(suffix, chunking):
    _assert_streaming_matches(
        {" count ": {"type": "integer"}, " label ": {"type": "string"}},
        [
            [(" count ", "7"), (" label ", "first")],
            [(" count ", "9")],
            [(" label ", "last")],
        ],
        [{" count ": 7, " label ": "first"}, {" count ": 9}, {" label ": "last"}],
        suffix,
        chunking,
    )


@pytest.mark.parametrize("chunking", ["whole", "tokens", "characters"])
@pytest.mark.parametrize(
    "marker_template",
    [
        "</tool_call{suffix}>",
        "</tool_calls{suffix}>",
        "<tool_call{suffix}>",
        "<tool_calls{suffix}>",
        "</tool_call{suffix}></tool_calls{suffix}>",
    ],
)
def test_structural_markers_inside_string_arg_value(suffix, chunking, marker_template):
    marker = marker_template.format(suffix=suffix)
    text_val = f"The call ends with {marker} and then stops."
    _assert_streaming_matches(
        {"path": {"type": "string"}, "text": {"type": "string"}},
        [[("path", "notes.txt"), ("text", text_val)]],
        [{"path": "notes.txt", "text": text_val}],
        suffix,
        chunking,
    )


@pytest.mark.parametrize("chunking", ["whole", "tokens", "characters"])
def test_structural_markers_inside_multiple_calls(suffix, chunking):
    first = f"First contains </tool_call{suffix}> and <tool_call{suffix}>."
    second = f"Second contains </tool_calls{suffix}> and <tool_calls{suffix}>."
    _assert_streaming_matches(
        {"path": {"type": "string"}, "text": {"type": "string"}},
        [
            [("path", "a.txt"), ("text", first)],
            [("path", "b.txt"), ("text", second)],
        ],
        [
            {"path": "a.txt", "text": first},
            {"path": "b.txt", "text": second},
        ],
        suffix,
        chunking,
    )


def test_structural_markers_inside_bare_tool_call(suffix):
    tokenizer = _StubTokenizer(suffix)
    request = ChatCompletionRequest(
        model="test-model",
        messages=[],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "record",
                    "parameters": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                    },
                },
            }
        ],
    )
    parser = HYV4ToolParser(tokenizer, tools=request.tools)
    val = f"Has </tool_calls{suffix}> and </tool_call{suffix}>."
    bare = _tool_call([("text", val)], suffix)
    res = parser.extract_tool_calls(bare, request)
    assert res.tools_called
    assert len(res.tool_calls) == 1
    assert json.loads(res.tool_calls[0].function.arguments) == {"text": val}


@pytest.mark.parametrize(
    "malformed_template",
    [
        "<tool_calls{s}><tool_call{s}>record<arg_key{s}>text</arg_key{s}><arg_value{s}>ok</arg_value{s}></tool_calls{s}>",
        "<tool_calls{s}><tool_call{s}>record</tool_call{s}></tool_call{s}></tool_calls{s}>",
        "<tool_calls{s}><tool_call{s}><tool_call{s}>record</tool_call{s}></tool_calls{s}>",
        "<tool_calls{s}><tool_call{s}>record<arg_key{s}>text</arg_key{s}><arg_value{s}>unclosed</tool_call{s}></tool_calls{s}>",
    ],
)
def test_strict_rejects_malformed_tags_outside_arg_value(suffix, malformed_template):
    tokenizer = _StubTokenizer(suffix)
    request = ChatCompletionRequest(model="test-model", messages=[], tools=[])
    parser = HYV4ToolParser(tokenizer, tools=request.tools)
    raw = malformed_template.format(s=suffix)
    res = parser.extract_tool_calls(raw, request)
    assert not res.tools_called
    assert res.tool_calls == []
    assert res.content == raw


@pytest.mark.parametrize("chunking", ["whole", "tokens", "characters"])
def test_streaming_missing_arg_value_close_isolates_broken_first_call(suffix, chunking):
    tokenizer = _StubTokenizer(suffix)
    request = ChatCompletionRequest(
        model="test-model",
        messages=[],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "text": {"type": "string"},
                        },
                    },
                },
            }
        ],
    )
    output = (
        f"<tool_calls{suffix}>"
        f"<tool_call{suffix}>write_file"
        f"<arg_key{suffix}>path</arg_key{suffix}>"
        f"<arg_value{suffix}>a.txt</arg_value{suffix}>"
        f"<arg_key{suffix}>text</arg_key{suffix}>"
        f"<arg_value{suffix}>hello</tool_call{suffix}>"
        f"<tool_call{suffix}>write_file"
        f"<arg_key{suffix}>path</arg_key{suffix}>"
        f"<arg_value{suffix}>b.txt</arg_value{suffix}>"
        f"<arg_key{suffix}>text</arg_key{suffix}>"
        f"<arg_value{suffix}>bye</arg_value{suffix}>"
        f"</tool_call{suffix}></tool_calls{suffix}>"
    )

    # Non-streaming strict mode rejects the malformed block to content.
    ns = HYV4ToolParser(tokenizer, tools=request.tools).extract_tool_calls(
        output, request
    )
    assert not ns.tools_called
    assert ns.content == output

    parser = HYV4ToolParser(tokenizer, tools=request.tools)
    if chunking == "whole":
        chunks = [output]
    elif chunking == "tokens":
        chunks = tokenizer.pieces(output)
    else:
        request.tool_choice = "required"
        tag = get_model_structural_tag(
            "hy_v4", request.tools, "required", False, token_suffix=suffix
        )
        assert tag is not None
        request.structured_outputs = StructuredOutputsParams(
            structural_tag=tag.model_dump_json()
        )
        chunks = list(output)

    by_index: dict[int, str] = {}
    names: dict[int, str] = {}
    prev_text = ""
    prev_ids: list[int] = []
    for chunk in chunks:
        delta_ids = tokenizer.encode(chunk)
        cur_ids = prev_ids + delta_ids
        cur_text = prev_text + chunk
        delta = parser.extract_tool_calls_streaming(
            prev_text, cur_text, chunk, prev_ids, cur_ids, delta_ids, request
        )
        prev_text, prev_ids = cur_text, cur_ids
        if delta is None:
            continue
        for tc in delta.tool_calls or []:
            assert tc.function is not None
            if tc.function.name is not None:
                names[tc.index] = tc.function.name
            by_index[tc.index] = by_index.get(tc.index, "") + (
                tc.function.arguments or ""
            )

    assert names == {0: "write_file", 1: "write_file"}
    # First call stays visibly incomplete JSON; second call parses intact.
    with pytest.raises(json.JSONDecodeError):
        json.loads(by_index[0])
    assert json.loads(by_index[1]) == {"path": "b.txt", "text": "bye"}
