# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import random
from typing import Any

import pytest
from transformers import AutoTokenizer

from vllm.entrypoints.generate.base.protocol import (
    DeltaMessage,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.tool_parsers.granite4_tool_parser import Granite4ToolParser

MODEL = "ibm-granite/granite-4.0-h-tiny"


def create_complex_input(create_string_args: bool):
    coord_arg: dict | str = {
        "coordinates": [[23.54, 43.1], [-12.2, 54.3], [4, 5]],
        "coordinate_type": "latlong",
    }
    if create_string_args:
        # test granite behavior
        coord_arg = json.dumps(coord_arg)
    return [
        {"name": "find_bbox", "arguments": coord_arg},
        {
            "name": "get_stock_price",
            "arguments": {
                "symbol": "AAPL",
                "start_date": "2021-01-01",
                "end_date": "2021-12-31",
            },
        },
        {"name": "find_bbox", "arguments": coord_arg},
    ]


def random_chunks(s: str, min_len: int, max_len: int):
    chunks = []
    i = 0
    n = len(s)

    while i < n:
        size = random.randint(min_len, max_len)
        chunks.append(s[i : i + size])
        i += size

    return chunks


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL)


# create a variety of input chunk sizes
@pytest.mark.parametrize(
    "min_chunk, max_chunk",
    [
        (1, 1),
        (1, 2),
        (5, 7),
        (6, 20),
    ],
)
def test_tool_call_parser_complex(min_chunk: int, max_chunk: int, tokenizer):
    input_dicts = create_complex_input(True)

    formatted_tcs = [
        "<tool_call> " + json.dumps(call) + " </tool_call>" for call in input_dicts
    ]

    text_messages = [
        "Here goes the bbox call: \n",
        " Now the stock price call: \n ",
        " Now another bbox call: \n ",
        " See? I'm a helpful assistant.",
    ]

    test_input = (
        text_messages[0]
        + formatted_tcs[0]
        + text_messages[1]
        + formatted_tcs[1]
        + text_messages[2]
        + formatted_tcs[2]
        + text_messages[3]
    )

    any_chat_request = ChatCompletionRequest(
        seed=42,
        model=MODEL,
        messages=[],
    )

    parser = Granite4ToolParser(tokenizer=tokenizer)

    delta_messages = list[DeltaMessage]()
    for text in random_chunks(test_input, min_chunk, max_chunk):
        delta = parser.extract_tool_calls_streaming(
            previous_text="",
            current_text="",
            delta_text=text,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=any_chat_request,
        )
        if delta is not None:
            delta_messages.append(delta)

    content = ""
    tool_calls = list[dict[str, Any]]()

    current_name = "__start__"
    current_args = ""

    for msg in delta_messages:
        if msg.content:
            content += msg.content
        for tool_call in msg.tool_calls:
            if delta_func := tool_call.function:
                if delta_func.name is not None:
                    if current_name == "__start__":
                        current_name = delta_func.name

                    if delta_func.name != current_name:
                        tool_calls.append(
                            {
                                "name": current_name,
                                "arguments": json.loads(current_args),
                            }
                        )
                        current_name = delta_func.name
                        current_args = ""

                if delta_func.arguments:
                    current_args += delta_func.arguments

    if current_name != "__start__":
        tool_calls.append({"name": current_name, "arguments": json.loads(current_args)})

    assert content == "".join(text_messages)
    assert tool_calls == create_complex_input(False)


NESTED_END_TAG_ARGUMENTS = {"city": "prefix </tool_call> suffix"}
# json.dumps writes the inner quotes as \", so the string tracking has to honour
# the escape: without it the string looks closed and the end tag closes the call.
NESTED_END_TAG_QUOTED_ARGUMENTS = {"command": 'grep -n "</tool_call>" output.log'}

NESTED_END_TAG_CASES = [
    pytest.param(NESTED_END_TAG_ARGUMENTS, id="tag-in-string"),
    pytest.param(NESTED_END_TAG_QUOTED_ARGUMENTS, id="tag-after-escaped-quotes"),
]


def nested_end_tag_input(arguments: dict[str, Any]) -> tuple[str, str]:
    text_before = "Here goes the weather call: \n"
    text_after = " See? I'm a helpful assistant."
    tool_call = {"name": "get_weather", "arguments": arguments}
    model_output = (
        text_before
        + "<tool_call> "
        + json.dumps(tool_call)
        + " </tool_call>"
        + text_after
    )
    return model_output, text_before + text_after


@pytest.mark.parametrize(
    "min_chunk, max_chunk",
    [
        (1, 1),
        (1, 2),
        (5, 7),
        (6, 20),
        (10_000, 10_000),
    ],
)
@pytest.mark.parametrize("arguments", NESTED_END_TAG_CASES)
def test_end_tag_inside_argument_streaming(
    min_chunk: int, max_chunk: int, arguments: dict[str, Any], tokenizer
):
    # A literal end token inside a string argument must not close the tool call.
    model_output, expected_content = nested_end_tag_input(arguments)
    request = ChatCompletionRequest(seed=42, model=MODEL, messages=[])
    parser = Granite4ToolParser(tokenizer=tokenizer)

    content = ""
    tool_calls = list[dict[str, Any]]()
    current_name = "__start__"
    current_args = ""

    for text in random_chunks(model_output, min_chunk, max_chunk):
        delta = parser.extract_tool_calls_streaming(
            previous_text="",
            current_text="",
            delta_text=text,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=request,
        )
        if delta is None:
            continue
        if delta.content:
            content += delta.content
        for tool_call in delta.tool_calls:
            delta_func = tool_call.function
            if delta_func.name is not None:
                current_name = delta_func.name
            if delta_func.arguments:
                current_args += delta_func.arguments

    if current_name != "__start__":
        tool_calls.append({"name": current_name, "arguments": json.loads(current_args)})

    assert content == expected_content
    assert tool_calls == [{"name": "get_weather", "arguments": arguments}]


@pytest.mark.parametrize("arguments", NESTED_END_TAG_CASES)
def test_end_tag_inside_argument_non_streaming(arguments: dict[str, Any], tokenizer):
    model_output, expected_content = nested_end_tag_input(arguments)
    request = ChatCompletionRequest(seed=42, model=MODEL, messages=[])
    parser = Granite4ToolParser(tokenizer=tokenizer)

    result = parser.extract_tool_calls(model_output, request)

    assert result.tools_called
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].function.name == "get_weather"
    assert json.loads(result.tool_calls[0].function.arguments) == arguments
    assert result.content == expected_content
