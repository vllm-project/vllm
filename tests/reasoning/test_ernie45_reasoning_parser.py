# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from tests.reasoning.utils import run_reasoning_extraction
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.abstract_parser import DelegatingParser
from vllm.reasoning import ReasoningParser, ReasoningParserManager

parser_name = "ernie45"

REASONING_MODEL_NAME = "baidu/ERNIE-4.5-21B-A3B-Thinking"


@pytest.fixture(scope="module")
def ernie45_tokenizer() -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(REASONING_MODEL_NAME)


# 带 </think>，非stream
WITH_THINK = {
    "output": "abc</think>def",
    "reasoning": "abc",
    "content": "def",
}
# 带 </think>，stream
WITH_THINK_STREAM = {
    "output": "abc</think>def",
    "reasoning": "abc",
    "content": "def",
}
# without </think>, all is reasoning
WITHOUT_THINK = {
    "output": "abc",
    "reasoning": "abc",
    "content": None,
}
# without </think>, all is reasoning
WITHOUT_THINK_STREAM = {
    "output": "abc",
    "reasoning": "abc",
    "content": None,
}

COMPLETE_REASONING = {
    "output": "abc</think>",
    "reasoning": "abc",
    "content": None,
}
MULTILINE_REASONING = {
    "output": "abc\nABC</think>def\nDEF",
    "reasoning": "abc\nABC",
    "content": "def\nDEF",
}

TEST_CASES = [
    pytest.param(
        False,
        WITH_THINK,
        id="with_think",
    ),
    pytest.param(
        True,
        WITH_THINK_STREAM,
        id="with_think_stream",
    ),
    pytest.param(
        False,
        WITHOUT_THINK,
        id="without_think",
    ),
    pytest.param(
        True,
        WITHOUT_THINK_STREAM,
        id="without_think_stream",
    ),
    pytest.param(
        False,
        COMPLETE_REASONING,
        id="complete_reasoning",
    ),
    pytest.param(
        True,
        COMPLETE_REASONING,
        id="complete_reasoning_stream",
    ),
    pytest.param(
        False,
        MULTILINE_REASONING,
        id="multiline_reasoning",
    ),
    pytest.param(
        True,
        MULTILINE_REASONING,
        id="multiline_reasoning_stream",
    ),
]


@pytest.mark.parametrize("streaming, param_dict", TEST_CASES)
def test_reasoning(
    streaming: bool,
    param_dict: dict,
    ernie45_tokenizer,
):
    output = ernie45_tokenizer.tokenize(param_dict["output"])
    output_tokens: list[str] = []
    for token in output:
        one_token = ernie45_tokenizer.convert_tokens_to_string([token])
        if one_token:
            output_tokens.append(one_token)

    parser: ReasoningParser = ReasoningParserManager.get_reasoning_parser(parser_name)(
        ernie45_tokenizer
    )

    reasoning, content = run_reasoning_extraction(
        parser, output_tokens, streaming=streaming
    )

    print()

    assert reasoning == param_dict["reasoning"]
    assert content == param_dict["content"]


@pytest.mark.parametrize(
    "delta_text, reasoning, content",
    [
        # </think>, <response> and </response> arrive in one multi-token delta,
        # for example with speculative decoding.
        ("abc</think>\n\n<response>\ndef\n</response>\n", "abc", "\ndef\n"),
        ("abc</think>\n<response>def</response>", "abc", "def"),
        # No <response>: the closing tag is still cut off.
        ("abc</think>def</response>", "abc", "def"),
    ],
)
def test_streaming_multi_token_delta_with_response_tags(
    ernie45_tokenizer, delta_text: str, reasoning: str, content: str
):
    parser: ReasoningParser = ReasoningParserManager.get_reasoning_parser(parser_name)(
        ernie45_tokenizer
    )
    token_ids = ernie45_tokenizer.encode(delta_text, add_special_tokens=False)

    delta = parser.extract_reasoning_streaming(
        "", delta_text, delta_text, [], token_ids, token_ids
    )

    assert delta is not None
    assert delta.reasoning == reasoning
    assert delta.content == content


@pytest.mark.parametrize(
    "delta_text",
    [
        "abc</think>\n\n<response>\ndef\n</response>\n",
        "abc</think>\n<response>def</response>",
        "abc</think>def</response>",
    ],
)
def test_end_detection_agrees_with_extraction(ernie45_tokenizer, delta_text: str):
    """The structured-output gate must see the end of reasoning where the
    frontend extraction puts it, for the same multi-token deltas."""
    parser: ReasoningParser = ReasoningParserManager.get_reasoning_parser(parser_name)(
        ernie45_tokenizer
    )
    token_ids = ernie45_tokenizer.encode(delta_text, add_special_tokens=False)
    think_end = token_ids.index(parser.end_token_id)
    before_end = token_ids[:think_end]

    assert not parser.is_reasoning_end(before_end)
    assert parser.is_reasoning_end(token_ids)
    assert not parser.is_reasoning_end_streaming(before_end, before_end)
    assert parser.is_reasoning_end_streaming(token_ids, token_ids[think_end:])


@pytest.mark.parametrize(
    "delta_text, reasoning, content",
    [
        ("abc</think>\n\n<response>\ndef\n</response>\n", "abc", "\ndef\n"),
        ("abc</think>\n<response>def</response>", "abc", "def"),
    ],
)
def test_parse_delta_multi_token_delta_with_response_tags(
    ernie45_tokenizer, delta_text: str, reasoning: str, content: str
):
    """Same deltas through the unified parser, as the serving layer drives it."""

    class _Ernie45Parser(DelegatingParser):
        reasoning_parser_cls = ReasoningParserManager.get_reasoning_parser(parser_name)

    parser = _Ernie45Parser(ernie45_tokenizer)
    request = ChatCompletionRequest(
        model="ernie45", messages=[{"role": "user", "content": "hi"}]
    )
    token_ids = ernie45_tokenizer.encode(delta_text, add_special_tokens=False)

    delta = parser.parse_delta(delta_text, token_ids, request, finished=False)

    assert delta is not None
    assert delta.reasoning == reasoning
    assert delta.content == content
