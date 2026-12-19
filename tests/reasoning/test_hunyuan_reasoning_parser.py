# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from tests.reasoning.utils import run_reasoning_extraction
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser import ParserManager
from vllm.reasoning import ReasoningParser, ReasoningParserManager
from vllm.reasoning.hunyuan_a13b_reasoning_parser import HunyuanA13BReasoningParser

parser_name = "hunyuan_a13b"
START_REASONING = "<think>\n"
START_RESPONSE = "\n</think>\n<answer>\n"
END_RESPONSE = "\n</answer>"

NO_REASONING_QUICK_THOUGHT = {
    "output": f"{START_REASONING}{START_RESPONSE}This is the rest{END_RESPONSE}",  # noqa: E501
    "reasoning": None,
    "content": "This is the rest",
}

SIMPLE_REASONING = {
    "output": f"{START_REASONING}This is a reasoning section{START_RESPONSE}This is the rest{END_RESPONSE}",  # noqa: E501
    "reasoning": "This is a reasoning section",
    "content": "This is the rest",
}
COMPLETE_REASONING = {
    "output": f"{START_REASONING}This is a reasoning section{START_RESPONSE}",
    "reasoning": "This is a reasoning section",
    "content": None,
}

COMPLETE_REASONING_WITH_SYMBOL = {
    "output": f"{START_REASONING}This is a reasoning section!{START_RESPONSE}",
    "reasoning": "This is a reasoning section!",
    "content": None,
}
NO_REASONING = {
    "output": "This is content",
    "reasoning": None,
    "content": "This is content",
}
MULTIPLE_LINES = {
    "output": f"{START_REASONING}This\nThat{START_RESPONSE}This is the rest\nThat",
    "reasoning": "This\nThat",
    "content": "This is the rest\nThat",
}
REASONING_WITH_THINK = {
    "output": f"{START_REASONING}This is a reasoning section{START_RESPONSE}This is the rest",  # noqa: E501
    "reasoning": "This is a reasoning section",
    "content": "This is the rest",
}
COMPLETE_REASONING_WITH_THINK = {
    "output": f"{START_REASONING}This is a reasoning section{START_RESPONSE}",
    "reasoning": "This is a reasoning section",
    "content": None,
}
MULTIPLE_LINES_WITH_THINK = {
    "output": f"{START_REASONING}This\nThat{START_RESPONSE}This is the rest\nThat",
    "reasoning": "This\nThat",
    "content": "This is the rest\nThat",
}

TEST_CASES = [
    pytest.param(
        False,
        SIMPLE_REASONING,
        id="simple_reasoning",
    ),
    pytest.param(
        False,
        COMPLETE_REASONING,
        id="complete_reasoning",
    ),
    pytest.param(
        False,
        COMPLETE_REASONING_WITH_SYMBOL,
        id="complete_reasoning_with_symbol",
    ),
    pytest.param(
        False,
        NO_REASONING,
        id="no_reasoning",
    ),
    pytest.param(False, NO_REASONING_QUICK_THOUGHT, id="no_reasoning_quick"),
    pytest.param(
        False,
        MULTIPLE_LINES,
        id="multiple_lines",
    ),
    pytest.param(
        False,
        REASONING_WITH_THINK,
        id="reasoning_with_think",
    ),
    pytest.param(
        False,
        COMPLETE_REASONING_WITH_THINK,
        id="complete_reasoning_with_think",
    ),
    pytest.param(
        False,
        MULTIPLE_LINES_WITH_THINK,
        id="multiple_lines_with_think",
    ),
    pytest.param(
        True,
        SIMPLE_REASONING,
        id="simple_reasoning_streaming",
    ),
    pytest.param(
        True,
        COMPLETE_REASONING,
        id="complete_reasoning_streaming",
    ),
    pytest.param(
        True,
        NO_REASONING,
        id="no_reasoning_streaming",
    ),
    pytest.param(True, NO_REASONING_QUICK_THOUGHT, id="no_reasoning_quick_stream"),
    pytest.param(
        True,
        MULTIPLE_LINES,
        id="multiple_lines_streaming",
    ),
    pytest.param(
        True,
        REASONING_WITH_THINK,
        id="reasoning_with_think_streaming",
    ),
    pytest.param(
        True,
        COMPLETE_REASONING_WITH_THINK,
        id="complete_reasoning_with_think_streaming",
    ),
    pytest.param(
        True,
        MULTIPLE_LINES_WITH_THINK,
        id="multiple_lines_with_think_streaming",
    ),
]

# Global tokenizer initialization to avoid repeated loading
tokenizer = AutoTokenizer.from_pretrained("tencent/Hunyuan-A13B-Instruct")


@pytest.mark.parametrize("streaming, param_dict", TEST_CASES)
def test_reasoning(
    streaming: bool,
    param_dict: dict,
):
    output = tokenizer.tokenize(param_dict["output"])
    # decode everything to tokens
    output_tokens: list[str] = [
        tokenizer.convert_tokens_to_string([token]) for token in output
    ]
    parser: ReasoningParser = ReasoningParserManager.get_reasoning_parser(parser_name)(
        tokenizer
    )

    reasoning, content = run_reasoning_extraction(
        parser, output_tokens, streaming=streaming
    )

    assert reasoning == param_dict["reasoning"]
    assert content == param_dict["content"]


def _new_parser() -> HunyuanA13BReasoningParser:
    return HunyuanA13BReasoningParser(tokenizer)


END_DETECTION_OUTPUTS = [
    pytest.param(SIMPLE_REASONING["output"], id="simple_reasoning"),
    pytest.param(NO_REASONING_QUICK_THOUGHT["output"], id="quick_thought"),
    pytest.param(MULTIPLE_LINES["output"], id="multiple_lines"),
    pytest.param(COMPLETE_REASONING_WITH_SYMBOL["output"], id="with_symbol"),
]


@pytest.mark.parametrize("output", END_DETECTION_OUTPUTS)
def test_reasoning_end_gate_matches_streaming_extraction(output: str):
    """The structured-output manager uses its own parser instance and never
    calls `extract_reasoning_streaming`, so end detection must work from token
    ids alone and fire on the same token where extraction switches to the
    answer."""
    ids = tokenizer.encode(output, add_special_tokens=False)

    extractor = _new_parser()
    extraction_end = None
    for i in range(1, len(ids) + 1):
        extractor.extract_reasoning_streaming(
            tokenizer.decode(ids[: i - 1]),
            tokenizer.decode(ids[:i]),
            tokenizer.decode(ids[i - 1 : i]),
            ids[: i - 1],
            ids[:i],
            ids[i - 1 : i],
        )
        if extractor.current_state == "response":
            extraction_end = i
            break
    assert extraction_end is not None

    gate = _new_parser()
    gate_steps = [
        i
        for i in range(1, len(ids) + 1)
        if gate.is_reasoning_end_streaming(ids[:i], ids[i - 1 : i])
    ]
    assert gate_steps == [extraction_end]
    assert not gate.is_reasoning_end(ids[: extraction_end - 1])
    assert gate.is_reasoning_end(ids[:extraction_end])


def test_is_reasoning_end_streaming_marker_across_steps():
    ids = tokenizer.encode(SIMPLE_REASONING["output"], add_special_tokens=False)
    parser = _new_parser()
    end = len(tokenizer.encode(COMPLETE_REASONING["output"], add_special_tokens=False))

    # Several tokens accepted at once, e.g. speculative decoding.
    assert parser.is_reasoning_end_streaming(ids[:end], iter(ids[end - 3 : end]))
    assert not parser.is_reasoning_end_streaming(ids[: end + 2], ids[end : end + 2])


def test_is_reasoning_end_ignores_prior_turns_in_prompt():
    """Earlier assistant turns keep `<think>...</answer>` in the prompt; they
    must not start the grammar for the current turn."""
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": SIMPLE_REASONING["output"]},
        {"role": "user", "content": "again"},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    parser = _new_parser()

    assert not parser.is_reasoning_end(prompt_ids)
    assert not parser.is_reasoning_end(
        prompt_ids + tokenizer.encode(START_REASONING, add_special_tokens=False)
    )
    assert parser.is_reasoning_end(
        prompt_ids
        + tokenizer.encode(COMPLETE_REASONING["output"], add_special_tokens=False)
    )


TOOL_TEMPLATE = (
    Path(__file__).parents[2] / "examples" / "tool_chat_template_hunyuan_a13b.jinja"
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
]
WEATHER_CALL = (
    '<tool_calls>[{"name": "get_weather", "arguments": {"city": "Tokyo"}}]</tool_calls>'
)


def _no_think_prompt_ids() -> list[int]:
    """enable_thinking=False ends the prompt with "<think>\n\n</think>\n", so
    the model writes only the rest of the think-end marker, "<answer>\n"."""
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is the weather in Tokyo?"}],
        chat_template=TOOL_TEMPLATE.read_text(),
        tools=TOOLS,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert prompt.endswith("<think>\n\n</think>\n")
    return tokenizer.encode(prompt, add_special_tokens=False)


def _serving_parser():
    parser_cls = ParserManager.get_parser(
        tool_parser_name=parser_name,
        reasoning_parser_name=parser_name,
        enable_auto_tools=True,
        tokenizer=tokenizer,
    )
    assert parser_cls is not None
    return parser_cls(tokenizer, None)


def _stream(output: str, prompt_ids: list[int]):
    request = ChatCompletionRequest(
        model="test-model", messages=[], tools=TOOLS, tool_choice="auto"
    )
    output_ids = tokenizer.encode(output, add_special_tokens=False)
    parser = _serving_parser()
    reasoning = content = ""
    calls: dict[int, list[str]] = {}
    for i, token_id in enumerate(output_ids):
        delta = parser.parse_delta(
            tokenizer.decode([token_id]),
            [token_id],
            request,
            prompt_token_ids=prompt_ids,
            finished=i == len(output_ids) - 1,
        )
        if delta is None:
            continue
        reasoning += delta.reasoning or ""
        content += delta.content or ""
        for tool_call in delta.tool_calls or []:
            call = calls.setdefault(tool_call.index, ["", ""])
            call[0] += tool_call.function.name or ""
            call[1] += tool_call.function.arguments or ""
    return (
        reasoning,
        content,
        [(name, json.loads(args)) for name, args in calls.values()],
    )


def test_prompt_closed_thinking_streams_tool_calls():
    reasoning, _, calls = _stream(
        f"<answer>\n{WEATHER_CALL}\n</answer>", _no_think_prompt_ids()
    )

    assert reasoning == ""
    assert calls == [("get_weather", {"city": "Tokyo"})]


@pytest.mark.parametrize(
    ("output", "content"),
    [
        pytest.param("<answer>\nHello there.\n</answer>", "Hello there.", id="answer"),
        pytest.param("Hello there.", "Hello there.", id="no_answer_tag"),
    ],
)
def test_prompt_closed_thinking_reply_is_content(output: str, content: str):
    prompt_ids = _no_think_prompt_ids()
    parser = _serving_parser()
    parser.set_prompt_token_ids(prompt_ids)
    request = ChatCompletionRequest(model="test-model", messages=[])

    assert parser.parse(output, request) == (None, content, [])

    streamed_reasoning, streamed_content, _ = _stream(output, prompt_ids)
    assert streamed_reasoning == ""
    # The closing "\n</answer>" still streams as content, as in thinking mode.
    assert streamed_content.removesuffix("\n</answer>") == content


def test_prompt_closed_thinking_reasoning_end_gate():
    """The serving parser passes output ids only; the structured-output manager
    passes prompt and output ids. Either way the gate fires once, on the token
    that completes "<answer>\n"."""
    prompt_ids = _no_think_prompt_ids()
    ids = tokenizer.encode("<answer>\nHello there.", add_special_tokens=False)
    answer_end = len(tokenizer.encode("<answer>\n", add_special_tokens=False))
    parser = _new_parser()
    parser.set_prompt_token_ids(prompt_ids)

    for prefix in ([], prompt_ids):
        gate_steps = [
            i
            for i in range(1, len(ids) + 1)
            if parser.is_reasoning_end_streaming(prefix + ids[:i], ids[i - 1 : i])
        ]
        assert gate_steps == [answer_end]
    assert not parser.is_reasoning_end(prompt_ids)

    # Several tokens accepted at once, e.g. speculative decoding.
    assert parser.is_reasoning_end_streaming(ids[:answer_end], ids[:answer_end])
    assert not parser.is_reasoning_end_streaming(
        ids[: answer_end + 2], ids[answer_end : answer_end + 2]
    )
