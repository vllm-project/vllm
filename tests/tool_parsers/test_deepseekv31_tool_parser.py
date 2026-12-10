# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from tests.tool_parsers.utils import (
    run_tool_extraction,
    run_tool_extraction_streaming,
    split_string_into_token_deltas,
)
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


_ARG_SHAPES = [
    ({"days": 1, "location": "Tokyo", "unit": "celsius"}, "pretty"),
    ({"days": 3}, "number_last"),
    ({"f": {"a": "b"}}, "nested_last"),
    ({"city": "Tokyo"}, "string_last"),
]

# (args, shape, join, json_indent) cases for
# test_streaming_argument_tail_in_closing_delta. Pretty-printed payloads run
# at joins 0/2/4/8; compact payloads run at joins 0/2/4 because at join 8
# the whole tool call can share one delta and is dropped by a separate,
# pre-existing bug (see the review discussion on this PR).
_STREAMING_TAIL_CASES = [
    *(  # pretty-printed arguments: the closing delta carries tails that
        # never contain '"}' (newline-then-}, 3}, inner brace), so only
        # the regex-based remainder recovery completes the JSON
        (args, shape, join, 2)
        for args, shape in _ARG_SHAPES
        for join in (0, 2, 4, 8)
    ),
    *(  # compact arguments (no indent): the closing delta does contain
        # '"}', so the legacy rindex fallback must also produce complete
        # JSON
        (args, shape, join, None)
        for args, shape in _ARG_SHAPES
        for join in (0, 2, 4)
    ),
]


@pytest.mark.parametrize(
    ("expected_args", "shape_id", "deltas_before_end", "json_indent"),
    _STREAMING_TAIL_CASES,
    ids=[
        f"{shape}-{join}-{'pretty' if indent == 2 else 'compact'}"
        for _, shape, join, indent in _STREAMING_TAIL_CASES
    ],
)
def test_streaming_argument_tail_in_closing_delta(
    parser,
    deepseekv31_tokenizer,
    expected_args: dict,
    shape_id: str,
    deltas_before_end: int,
    json_indent: int | None,
) -> None:
    # The closing tag can share a delta with the tail of the arguments
    # (e.g. stream_interval > 1 or spec decode). One-token-per-delta
    # streaming never exercises this path, so join the delta carrying
    # the end tag with the deltas before it.
    model_output = (
        "<｜tool▁calls▁begin｜>"
        f"<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{json.dumps(expected_args, indent=json_indent)}"
        "<｜tool▁call▁end｜>"
        "<｜tool▁calls▁end｜>"
    )
    deltas = split_string_into_token_deltas(deepseekv31_tokenizer, model_output)
    end = max(i for i, d in enumerate(deltas) if "<｜tool▁call▁end｜>" in d)
    join = min(deltas_before_end, end)
    if join:
        deltas[end - join : end + 1] = ["".join(deltas[end - join : end + 1])]

    reconstructor = run_tool_extraction_streaming(
        parser, deltas, assert_one_tool_per_delta=False
    )

    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function.name == "get_weather"
    assert (
        json.loads(reconstructor.tool_calls[0].function.arguments) == expected_args
    )
