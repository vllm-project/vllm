# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from tests.reasoning.utils import run_reasoning_extraction
from vllm.reasoning import ReasoningParser, ReasoningParserManager
from vllm.reasoning.hy_v3_reasoning_parser import HYV3ReasoningParser
from vllm.tokenizers import get_tokenizer

parser_name = "hy_v3"
MODEL = "tencent/Hy3-preview"


@pytest.fixture(scope="module")
def hy_v3_tokenizer():
    return get_tokenizer(tokenizer_name=MODEL)


WITH_THINK = {
    "output": "This is a reasoning section</think>This is the rest",
    "reasoning": "This is a reasoning section",
    "content": "This is the rest",
    "is_reasoning_end": True,
    "reasoning_effort": "high",
}

WITH_THINK_STREAM = {
    "output": "This is a reasoning section</think>This is the rest",
    "reasoning": "This is a reasoning section",
    "content": "This is the rest",
    "is_reasoning_end": True,
    "reasoning_effort": "high",
}

WITHOUT_THINK = {
    "output": "This is the rest",
    "reasoning": None,
    "content": "This is the rest",
    "is_reasoning_end": True,
    "reasoning_effort": "no_think",
}

WITHOUT_THINK_STREAM = {
    "output": "This is the rest",
    "reasoning": None,
    "content": "This is the rest",
    "is_reasoning_end": True,
    "reasoning_effort": "no_think",
}

WITH_REASONING_EFFORT_NONE = {
    "output": "This is the rest",
    "reasoning": None,
    "content": "This is the rest",
    "is_reasoning_end": True,
}

WITH_REASONING_EFFORT_NONE_STREAM = {
    "output": "This is the rest",
    "reasoning": None,
    "content": "This is the rest",
    "is_reasoning_end": True,
}

COMPLETE_REASONING = {
    "output": "This is a reasoning section</think>",
    "reasoning": "This is a reasoning section",
    "content": None,
    "is_reasoning_end": True,
    "reasoning_effort": "high",
}
MULTILINE_REASONING = {
    "output": "This is a reasoning\nsection</think>This is the rest\nThat",
    "reasoning": "This is a reasoning\nsection",
    "content": "This is the rest\nThat",
    "is_reasoning_end": True,
    "reasoning_effort": "high",
}
ONLY_OPEN_TAG = {
    "output": "This is a reasoning section",
    "reasoning": "This is a reasoning section",
    "content": None,
    "is_reasoning_end": False,
    "reasoning_effort": "high",
}

ONLY_OPEN_TAG_STREAM = {
    "output": "This is a reasoning section",
    "reasoning": "This is a reasoning section",
    "content": None,
    "is_reasoning_end": False,
    "reasoning_effort": "high",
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
        WITH_REASONING_EFFORT_NONE,
        id="with_reasoning_effort_none",
    ),
    pytest.param(
        True,
        WITH_REASONING_EFFORT_NONE_STREAM,
        id="with_reasoning_effort_none_stream",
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
    pytest.param(
        False,
        ONLY_OPEN_TAG,
        id="only_open_tag",
    ),
    pytest.param(
        True,
        ONLY_OPEN_TAG_STREAM,
        id="only_open_tag_stream",
    ),
]

STILL_REASONING_PROMPT = """<｜hy_begin▁of▁sentence｜>
You are a helpful assistant.
<｜reasoning_mode｜>reasoning_effort:high<｜hy_User｜>
What is the capital of France?<｜hy_Assistant｜>
<think>The user is asking for the capital of"""

DONE_REASONING_PROMPT = """<｜hy_begin▁of▁sentence｜>
You are a helpful assistant.
<｜reasoning_mode｜>reasoning_effort:high<｜hy_User｜>
What is the capital of France?<｜hy_Assistant｜>
<think>The user is asking for the capital of France.</think>
The capital of France is Paris."""

MULTI_TURN_STILL_REASONING_PROMPT = """<｜hy_begin▁of▁sentence｜>
You are a helpful assistant.
<｜reasoning_mode｜>reasoning_effort:high<｜hy_User｜>
What is the capital of France?<｜hy_Assistant｜
><think></think>The capital of France is Paris.<eos:6124c78e>
<｜hy_User｜>What about Chile?<｜hy_Assistant｜>
<think>The user is asking for the capital of"""

MULTI_TURN_DONE_REASONING_PROMPT = """<｜hy_begin▁of▁sentence｜>
You are a helpful assistant.
<｜reasoning_mode｜>reasoning_effort:high<｜hy_User｜>
What is the capital of France?<｜hy_Assistant｜
><think></think>The capital of France is Paris.<eos:6124c78e>
<｜hy_User｜>What about Chile?<｜hy_Assistant｜>
<think>The user is asking for the capital of Chile.</think>
The capital of Chile is Santiago."""

REASONING_END_TEST_CASES = [
    pytest.param(STILL_REASONING_PROMPT, False, id="still_reasoning"),
    pytest.param(DONE_REASONING_PROMPT, True, id="done_reasoning"),
    pytest.param(
        MULTI_TURN_STILL_REASONING_PROMPT, False, id="multi_turn_still_reasoning"
    ),
    pytest.param(
        MULTI_TURN_DONE_REASONING_PROMPT, True, id="multi_turn_done_reasoning"
    ),
]


@pytest.mark.parametrize("streaming, param_dict", TEST_CASES)
def test_reasoning(
    streaming: bool,
    param_dict: dict,
    hy_v3_tokenizer,
):
    output = hy_v3_tokenizer.tokenize(param_dict["output"])
    output_tokens: list[str] = [
        hy_v3_tokenizer.convert_tokens_to_string([token]) for token in output
    ]

    parser_kwargs = {}
    if "reasoning_effort" in param_dict:
        parser_kwargs["chat_template_kwargs"] = {
            "reasoning_effort": param_dict["reasoning_effort"]
        }
    parser: ReasoningParser = ReasoningParserManager.get_reasoning_parser(parser_name)(
        hy_v3_tokenizer,
        **parser_kwargs,
    )

    reasoning, content = run_reasoning_extraction(
        parser, output_tokens, streaming=streaming
    )

    assert reasoning == param_dict["reasoning"]
    assert content == param_dict["content"]

    output_ids = hy_v3_tokenizer.convert_tokens_to_ids(output)
    is_reasoning_end = parser.is_reasoning_end(output_ids)
    assert is_reasoning_end == param_dict["is_reasoning_end"]


@pytest.mark.parametrize("prompt, is_reasoning_end", REASONING_END_TEST_CASES)
def test_is_reasoning_end_full_prompt(
    prompt: str, is_reasoning_end: bool, hy_v3_tokenizer
):
    parser: ReasoningParser = ReasoningParserManager.get_reasoning_parser(parser_name)(
        hy_v3_tokenizer,
        chat_template_kwargs={"reasoning_effort": "high"},
    )
    tokens = hy_v3_tokenizer.tokenize(prompt)
    token_ids = hy_v3_tokenizer.convert_tokens_to_ids(tokens)
    check_is_reasoning_end = parser.is_reasoning_end(token_ids)
    assert check_is_reasoning_end == is_reasoning_end


def test_constructor_does_not_mutate_shared_chat_template_kwargs(hy_v3_tokenizer):
    parser_cls = ReasoningParserManager.get_reasoning_parser(parser_name)
    chat_template_kwargs = {"reasoning_effort": "low"}

    first_parser: ReasoningParser = parser_cls(
        hy_v3_tokenizer,
        chat_template_kwargs=chat_template_kwargs,
    )
    second_parser: ReasoningParser = parser_cls(
        hy_v3_tokenizer,
        chat_template_kwargs=chat_template_kwargs,
    )

    assert chat_template_kwargs == {"reasoning_effort": "low"}
    assert isinstance(first_parser, HYV3ReasoningParser)
    assert isinstance(second_parser, HYV3ReasoningParser)
    assert first_parser._identity_parser is None
    assert second_parser._identity_parser is None


def test_constructor_falls_back_to_outer_reasoning_effort(hy_v3_tokenizer):
    parser: ReasoningParser = ReasoningParserManager.get_reasoning_parser(parser_name)(
        hy_v3_tokenizer,
        reasoning_effort="low",
    )

    assert isinstance(parser, HYV3ReasoningParser)
    assert parser._identity_parser is None


class _StubHYV3Tokenizer:
    def __init__(self, token_suffix: str = "") -> None:
        self.init_kwargs = {"token_suffix": token_suffix} if token_suffix else {}
        self._vocab = {
            f"<think{token_suffix}>": 1,
            f"</think{token_suffix}>": 2,
        }

    def get_vocab(self) -> dict[str, int]:
        return self._vocab


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("token_ids", "expected"),
    [
        ([], 0),
        ([2, 20, 21], 0),
        ([10, 11, 2, 20, 21], 2),
        ([10, 11, 12], 3),
        ([1, 10, 11, 2, 20], 2),
        ([1, 2, 20], 0),
        ([1, 10, 11], 2),
    ],
)
def test_count_reasoning_tokens_thinking_mode(token_ids: list[int], expected: int):
    parser = HYV3ReasoningParser(
        _StubHYV3Tokenizer(token_suffix=":ext"),
        chat_template_kwargs={"reasoning_effort": "high"},
    )
    assert parser.count_reasoning_tokens(token_ids) == expected


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    "parser_kwargs",
    [
        {},
        {"chat_template_kwargs": {"reasoning_effort": "no_think"}},
    ],
)
def test_count_reasoning_tokens_no_think_returns_zero(parser_kwargs: dict):
    parser = HYV3ReasoningParser(_StubHYV3Tokenizer(), **parser_kwargs)
    assert parser.count_reasoning_tokens([1, 10, 11, 2, 20]) == 0
    assert parser.count_reasoning_tokens([10, 11, 2, 20]) == 0
