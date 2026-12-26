# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import TokenizersBackend

from tests.reasoning.utils import run_reasoning_extraction
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser import ParserManager
from vllm.reasoning.apertus_reasoning_parser import (
    INNER_PREFIX,
    INNER_SUFFIX,
    ApertusReasoningParser,
)

INNER = (INNER_PREFIX, INNER_SUFFIX)
ASSISTANT_START = "<|assistant_start|>"
TOOLS_START, TOOLS_END = "<|tools_prefix|>", "<|tools_suffix|>"
TOOL_PAYLOAD = '[{"get_weather": {"city": "Bern"}}]'


def make_tokenizer(markers: tuple[str, ...]) -> TokenizersBackend:
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")),
        unk_token="<unk>",
    )
    tokenizer.add_tokens([*markers, ASSISTANT_START, TOOLS_START, TOOLS_END])
    return tokenizer


@pytest.fixture
def apertus_tokenizer() -> TokenizersBackend:
    return make_tokenizer(INNER)


@pytest.mark.parametrize("streaming", [True, False])
def test_think_tags_do_not_delimit_reasoning(streaming):
    # `<think>` gets the lower ids here, as in the Apertus 1 base vocabulary.
    tokenizer = make_tokenizer(("<think>", "</think>", *INNER))
    parser = ApertusReasoningParser(tokenizer)
    answer = "<think>Answer</think>"
    output = [INNER_PREFIX, "Thought", INNER_SUFFIX, answer]

    assert run_reasoning_extraction(parser, output, streaming=streaming) == (
        "Thought",
        answer,
    )
    assert run_reasoning_extraction(
        ApertusReasoningParser(tokenizer), [answer], streaming=streaming
    ) == (None, answer)

    completed_reasoning_ids = tokenizer.encode("".join(output[:3]))
    if streaming:
        assert parser.is_reasoning_end_streaming(
            completed_reasoning_ids, tokenizer.encode(INNER_SUFFIX)
        )
    else:
        assert parser.is_reasoning_end(completed_reasoning_ids)


@pytest.mark.parametrize(
    "prompt, output, streaming, expected",
    [
        pytest.param(
            [ASSISTANT_START, INNER[0]],
            ["Thought", INNER[1], "Answer"],
            True,
            ("Thought", "Answer"),
            id="continue-open-stream",
        ),
        pytest.param(
            [ASSISTANT_START, INNER[0]],
            ["Thought"],
            False,
            ("Thought", None),
            id="continue-open-full",
        ),
        pytest.param(
            [INNER[0], ASSISTANT_START],
            ["Answer"],
            True,
            (None, "Answer"),
            id="new-turn",
        ),
    ],
)
def test_prompt_controls_reasoning(
    apertus_tokenizer, prompt, output, streaming, expected
):
    parser = ApertusReasoningParser(apertus_tokenizer)
    parser.set_prompt_token_ids(apertus_tokenizer.encode("".join(prompt)))

    assert run_reasoning_extraction(parser, output, streaming=streaming) == expected


def test_tool_call_ends_reasoning(apertus_tokenizer):
    parser = ApertusReasoningParser(apertus_tokenizer)
    call = TOOLS_START + TOOL_PAYLOAD + TOOLS_END
    output = INNER[0] + "Thought" + call

    assert run_reasoning_extraction(parser, [output]) == (
        "Thought",
        call,
    )
    call_ids = apertus_tokenizer.encode(call)
    output_ids = apertus_tokenizer.encode(output)
    assert parser.is_reasoning_end_streaming(output_ids, call_ids)
    assert parser.extract_content_ids(output_ids) == call_ids


@pytest.mark.parametrize(
    "prompt, start_chunks",
    [
        pytest.param("", [INNER[0]], id="generated-open"),
        pytest.param(ASSISTANT_START + INNER[0], [], id="prompt-open"),
    ],
)
def test_streaming_reasoning_to_tool_handoff(apertus_tokenizer, prompt, start_chunks):
    parser_cls = ParserManager.get_parser(
        reasoning_parser_name="apertus",
        tool_parser_name="apertus",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    request = ChatCompletionRequest(
        model="test-model",
        messages=[],
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
        tool_choice="auto",
    )
    parser = parser_cls(apertus_tokenizer, tools=request.tools)
    prompt_token_ids = apertus_tokenizer.encode(prompt, add_special_tokens=False)
    chunks = [*start_chunks, "Thought", TOOLS_START, TOOL_PAYLOAD, TOOLS_END]
    deltas = []
    for i, chunk in enumerate(chunks):
        delta = parser.parse_delta(
            chunk,
            apertus_tokenizer.encode(chunk, add_special_tokens=False),
            request,
            prompt_token_ids=prompt_token_ids if i == 0 else None,
            finished=i == len(chunks) - 1,
        )
        if delta is not None:
            deltas.append(delta)

    assert "".join(delta.reasoning or "" for delta in deltas) == "Thought"
    assert not any(delta.content for delta in deltas)
    functions = [
        call.function
        for delta in deltas
        for call in delta.tool_calls
        if call.function is not None
    ]
    assert [function.name for function in functions if function.name] == ["get_weather"]
    arguments = "".join(function.arguments or "" for function in functions)
    assert json.loads(arguments) == {"city": "Bern"}


def test_answer_after_tool_result(apertus_tokenizer):
    parser = ApertusReasoningParser(apertus_tokenizer)
    parser.set_prompt_token_ids(apertus_tokenizer.encode(ASSISTANT_START + INNER[0]))
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "tool", "tool_call_id": "call_1", "content": "sunny"}],
    )

    assert parser.extract_reasoning("The weather is sunny.", request) == (
        None,
        "The weather is sunny.",
    )


@pytest.mark.parametrize(
    "prompt",
    [
        pytest.param(ASSISTANT_START, id="fresh-turn"),
        pytest.param(ASSISTANT_START + INNER[0], id="prompt-open"),
    ],
)
def test_streaming_answer_after_tool_result(apertus_tokenizer, prompt):
    parser_cls = ParserManager.get_parser(
        reasoning_parser_name="apertus",
        tool_parser_name="apertus",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "tool", "tool_call_id": "call_1", "content": "sunny"}],
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
        tool_choice="auto",
    )
    parser = parser_cls(apertus_tokenizer, tools=request.tools)
    prompt_token_ids = apertus_tokenizer.encode(prompt, add_special_tokens=False)
    chunks = ["It", " is", " sunny"]
    content = []
    for i, chunk in enumerate(chunks):
        delta = parser.parse_delta(
            chunk,
            apertus_tokenizer.encode(chunk, add_special_tokens=False),
            request,
            prompt_token_ids=prompt_token_ids if i == 0 else None,
            finished=i == len(chunks) - 1,
        )
        if delta is not None and delta.content:
            content.append(delta.content)

    assert "".join(content) == "It is sunny"


@pytest.mark.parametrize(
    "chat_template_kwargs, prompt, expected",
    [
        pytest.param({"enable_thinking": False}, ASSISTANT_START, True, id="off"),
        pytest.param({}, ASSISTANT_START, True, id="template-default"),
        pytest.param(
            {"enable_thinking": False},
            ASSISTANT_START + INNER[0],
            False,
            id="off-prompt-open",
        ),
        pytest.param({"enable_thinking": True}, ASSISTANT_START, False, id="on"),
        pytest.param(None, ASSISTANT_START, False, id="unknown"),
    ],
)
def test_thinking_off_ends_reasoning_at_turn_boundary(
    apertus_tokenizer, chat_template_kwargs, prompt, expected
):
    """Structured output applies from the first token when thinking is off."""
    kwargs = {}
    if chat_template_kwargs is not None:
        kwargs["chat_template_kwargs"] = chat_template_kwargs
    parser = ApertusReasoningParser(apertus_tokenizer, **kwargs)
    prompt_ids = apertus_tokenizer.encode(prompt, add_special_tokens=False)

    assert parser.is_reasoning_end(prompt_ids) is expected


@pytest.mark.parametrize(
    "tool_choice, call",
    [
        pytest.param(
            "required",
            '[{"name": "get_weather", "parameters": {"city": "Bern"}}]',
            id="required",
        ),
        pytest.param(
            {"type": "function", "function": {"name": "get_weather"}},
            '{"city": "Bern"}',
            id="named",
        ),
    ],
)
def test_forced_tool_call_content_is_json(apertus_tokenizer, tool_choice, call):
    parser_cls = ParserManager.get_parser(
        reasoning_parser_name="apertus",
        tool_parser_name="apertus",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    request = ChatCompletionRequest(
        model="test-model",
        messages=[],
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
        tool_choice=tool_choice,
    )
    parser = parser_cls(apertus_tokenizer, tools=request.tools)
    output = INNER[0] + "Thought" + TOOLS_START + call

    reasoning, content, tool_calls = parser.parse(
        output, request, enable_auto_tools=True
    )

    assert reasoning == "Thought"
    assert content is None
    assert tool_calls is not None
    assert [(c.name, json.loads(c.arguments)) for c in tool_calls] == [
        ("get_weather", {"city": "Bern"})
    ]
