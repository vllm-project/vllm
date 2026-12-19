# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from tests.reasoning.utils import run_reasoning_extraction
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.parser_manager import ParserManager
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
    "chunks",
    [
        pytest.param(
            (
                "step",
                "</think>",
                "\n\n",
                "<response>",
                "\nanswer\n",
                "</response>",
                "\n",
            ),
            id="separate-markers",
        ),
        pytest.param(
            ("step</think>\n\n<response>", "\nanswer\n</response>\n"),
            id="shared-boundary-chunk",
        ),
        pytest.param(
            ("step</think>\n\n<res", "ponse>answer</res", "ponse>\n"),
            id="split-wrapper",
        ),
        pytest.param(
            ("step", "</think>\n", "answer", "</response>"),
            id="missing-response-opener",
        ),
    ],
)
def test_serving_stream_matches_complete_response(ernie45_tokenizer, chunks):
    parser_cls = ParserManager.get_parser(reasoning_parser_name=parser_name)
    assert parser_cls is not None
    request = ChatCompletionRequest(model=REASONING_MODEL_NAME, messages=[])
    expected_reasoning, expected_content, _ = parser_cls(ernie45_tokenizer).parse(
        "".join(chunks), request
    )
    parser = parser_cls(ernie45_tokenizer)
    reasoning, content = [], []
    for index, chunk in enumerate(chunks):
        delta = parser.parse_delta(
            chunk,
            ernie45_tokenizer.encode(chunk, add_special_tokens=False),
            request,
            finished=index == len(chunks) - 1,
        )
        if delta is not None:
            reasoning.append(delta.reasoning or "")
            content.append(delta.content or "")
        if chunk == "\nanswer\n":
            assert "".join(content) == expected_content

    assert "".join(reasoning) == expected_reasoning
    assert "".join(content) == expected_content


@pytest.mark.parametrize("current_turn_closed", [False, True])
def test_serving_stream_uses_current_turn_reasoning_end(
    ernie45_tokenizer, current_turn_closed
):
    parser_cls = ParserManager.get_parser(reasoning_parser_name=parser_name)
    assert parser_cls is not None
    parser = parser_cls(ernie45_tokenizer)
    request = ChatCompletionRequest(model=REASONING_MODEL_NAME, messages=[])
    prompt = (
        "<|im_start|>assistant\n<think>previous step</think>\n<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    if current_turn_closed:
        prompt += "<think>current step</think>"
    prompt_ids = ernie45_tokenizer.encode(prompt, add_special_tokens=False)
    assert parser.is_reasoning_end(prompt_ids) is current_turn_closed
    delta = parser.parse_delta(
        "next text",
        ernie45_tokenizer.encode("next text", add_special_tokens=False),
        request,
        prompt_token_ids=prompt_ids,
        finished=False,
    )

    assert delta is not None
    assert delta.reasoning == (None if current_turn_closed else "next text")
    assert delta.content == ("next text" if current_turn_closed else None)
