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


@pytest.mark.parametrize(
    "kwargs", [{}, {"add_generation_prompt": True}], ids=["omitted", "explicit_true"]
)
def test_final_assistant_prefix_stays_open(kwargs):
    prompt = render(
        [
            {"role": "user", "content": "Complete this sentence."},
            {"role": "assistant", "content": "The answer is ", "prefix": True},
        ],
        **kwargs,
    )

    assert prompt.endswith("<｜Assistant｜></think>The answer is ")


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
