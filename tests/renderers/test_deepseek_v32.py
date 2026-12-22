# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock

import pytest

from tests.tokenizers_.test_deepseek_v4 import FakeHfTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.renderers import BaseRenderer
from vllm.tokenizers.deepseek_v32 import get_deepseek_v32_tokenizer


def render(messages, **kwargs):
    tokenizer = get_deepseek_v32_tokenizer(FakeHfTokenizer())
    return tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)


def test_add_generation_prompt_false_omits_final_assistant_prefix():
    prompt = render(
        [{"role": "user", "content": "What is 2+2?"}],
        thinking=False,
        add_generation_prompt=False,
    )

    assert prompt == "<｜begin▁of▁sentence｜><｜User｜>What is 2+2?"


def test_add_generation_prompt_opens_a_new_turn_after_final_assistant():
    prompt = render(
        [
            {"role": "user", "content": "Say hello."},
            {"role": "assistant", "content": "Hello."},
        ],
        thinking=False,
        add_generation_prompt=True,
    )

    assert prompt.endswith(
        "<｜Assistant｜></think>Hello.<｜end▁of▁sentence｜><｜Assistant｜></think>"
    )


def test_continue_final_message_keeps_assistant_message_open():
    prompt = render(
        [
            {"role": "user", "content": "Complete this sentence."},
            {"role": "assistant", "content": "The answer is "},
        ],
        thinking=False,
        add_generation_prompt=False,
        continue_final_message=True,
    )

    assert prompt.endswith("<｜Assistant｜></think>The answer is ")
    assert "<｜end▁of▁sentence｜>" not in prompt


def test_continue_final_reasoning_keeps_thinking_open():
    prompt = render(
        [
            {"role": "user", "content": "Explain your answer."},
            {"role": "assistant", "content": None, "reasoning": "Let me consider "},
        ],
        thinking=True,
        add_generation_prompt=False,
        continue_final_message=True,
    )

    assert prompt.endswith("<｜Assistant｜><think>Let me consider ")
    assert "</think>" not in prompt
    assert "<｜end▁of▁sentence｜>" not in prompt


def test_continue_final_content_requires_reasoning_in_thinking_mode():
    with pytest.raises(ValueError, match="without reasoning/tool_calls"):
        render(
            [
                {"role": "user", "content": "Complete this sentence."},
                {"role": "assistant", "content": "The answer is "},
            ],
            thinking=True,
            add_generation_prompt=False,
            continue_final_message=True,
        )


def test_continue_final_message_requires_final_assistant_message():
    with pytest.raises(ValueError, match="last message is not from the assistant"):
        render(
            [{"role": "user", "content": "What is 2+2?"}],
            continue_final_message=True,
        )


def test_continue_final_message_through_chat_request():
    request = ChatCompletionRequest(
        model="deepseek-ai/DeepSeek-V3.2",
        messages=[
            {"role": "user", "content": "Complete this sentence."},
            {"role": "assistant", "content": None, "reasoning": "Let me consider "},
        ],
        reasoning_effort="high",
        add_generation_prompt=False,
        continue_final_message=True,
    )
    params = BaseRenderer.resolve_chat_params(
        MagicMock(chat_template_config=None), request.build_chat_params()
    )
    kwargs = params.get_apply_chat_template_kwargs()

    prompt = render(request.messages, **kwargs)

    assert prompt.endswith("<｜Assistant｜><think>Let me consider ")
    assert "<｜end▁of▁sentence｜>" not in prompt


USER = {"role": "user", "content": "Hi"}
NOTE = {"role": "system", "content": "NOTE"}
TOOL_ROUND = [
    USER,
    {
        "role": "assistant",
        "reasoning": "Look it up.",
        "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}] * 2,
    },
    {"role": "tool", "content": "RESULT"},
    {"role": "tool", "content": "RESULT"},
]


@pytest.mark.parametrize(
    ("messages", "expected_end"),
    [
        ([USER, NOTE], "<｜User｜>HiNOTE<｜Assistant｜><think>"),
        ([USER, NOTE, NOTE], "<｜User｜>HiNOTENOTE<｜Assistant｜><think>"),
        (
            [USER, NOTE, {"role": "assistant", "content": "Hello!"}, USER],
            (
                "<｜User｜>HiNOTE<｜Assistant｜></think>Hello!<｜end▁of▁sentence｜>"
                "<｜User｜>Hi<｜Assistant｜><think>"
            ),
        ),
        ([*TOOL_ROUND, NOTE], "\n</function_results>NOTE\n\n<think>"),
        (
            [*TOOL_ROUND, NOTE, USER],
            "\n</function_results>NOTE\n\n</think><｜User｜>Hi<｜Assistant｜><think>",
        ),
        (
            [USER, NOTE, USER],
            "HiNOTE<｜Assistant｜></think><｜User｜>Hi<｜Assistant｜><think>",
        ),
        ([NOTE], "<｜begin▁of▁sentence｜>NOTE<｜Assistant｜><think>"),
    ],
)
def test_system_turn_renders_before_the_assistant_transition(messages, expected_end):
    assert render(messages, thinking=True).endswith(expected_end)


def test_trailing_system_turn_honors_add_generation_prompt_false():
    prompt = render([USER, NOTE], thinking=True, add_generation_prompt=False)

    assert prompt == "<｜begin▁of▁sentence｜><｜User｜>HiNOTE"
