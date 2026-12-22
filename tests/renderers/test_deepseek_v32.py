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


def _request_tools():
    return [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]


def _encode_reference(messages, *, thinking_mode: str = "chat"):
    from vllm.tokenizers.deepseek_v32_encoding import encode_messages

    return encode_messages(
        messages,
        thinking_mode=thinking_mode,
        drop_thinking=bool(messages and messages[-1]["role"] == "user"),
        add_generation_prompt=True,
        continue_final_message=False,
    )


def test_attaches_request_tools_to_existing_system_message():
    messages = [
        {"role": "system", "content": "You are a strict JSON assistant."},
        {"role": "user", "content": "What is the weather in Tokyo?"},
    ]

    prompt = render(messages, tools=_request_tools(), thinking=False)

    expected = _encode_reference(
        [{**messages[0], "tools": _request_tools()}, messages[1]]
    )
    assert prompt == expected
    assert prompt.startswith(
        "<｜begin▁of▁sentence｜>You are a strict JSON assistant.\n\n## Tools"
    )
    assert prompt.count("## Tools") == 1


@pytest.mark.parametrize("messages", [[], [{"role": "user", "content": "Hi"}]])
def test_request_tools_without_a_system_message(messages):
    prompt = render(messages, tools=_request_tools(), thinking=False)

    expected = _encode_reference(
        [{"role": "system", "tools": _request_tools()}, *messages]
    )
    assert prompt == expected
    assert prompt.startswith("<｜begin▁of▁sentence｜>\n\n## Tools")


def test_request_tools_override_system_message_tools():
    message_tools = [
        {
            "type": "function",
            "function": {
                "name": "message_level_tool",
                "description": "Should not be rendered",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    system_message = {
        "role": "system",
        "content": "You are helpful.",
        "tools": message_tools,
    }
    user_message = {"role": "user", "content": "What is the weather in Tokyo?"}

    prompt = render(
        [system_message, user_message], tools=_request_tools(), thinking=False
    )

    expected = _encode_reference(
        [{**system_message, "tools": _request_tools()}, user_message]
    )
    assert prompt == expected
    assert '"name": "get_weather"' in prompt
    assert "message_level_tool" not in prompt


@pytest.mark.parametrize("thinking", [False, True])
def test_later_system_message_preserves_request_tools_prefix(thinking):
    user = {"role": "user", "content": "Hi"}
    note = {"role": "system", "content": "NOTE"}
    tools = _request_tools()

    prefix = render([user], tools=tools, thinking=thinking)
    prompt = render([user, note], tools=tools, thinking=thinking)

    assert prompt.startswith(prefix)
    assert prompt.count("## Tools") == 1
    assert "NOTE" in prompt


def test_attaches_request_tools_to_leading_system_message_only():
    messages = [
        {"role": "system", "content": "First system."},
        {"role": "user", "content": "Hi"},
        {"role": "system", "content": "Second system."},
        {"role": "user", "content": "What is the weather in Tokyo?"},
    ]

    prompt = render(messages, tools=_request_tools(), thinking=False)

    expected = _encode_reference(
        [{**messages[0], "tools": _request_tools()}, *messages[1:]]
    )
    assert prompt == expected
    assert "First system.\n\n## Tools" in prompt
    assert prompt.count("## Tools") == 1


def test_request_tools_do_not_mutate_caller_messages():
    import copy

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is the weather in Tokyo?"},
    ]
    snapshot = copy.deepcopy(messages)

    render(messages, tools=_request_tools(), thinking=False)

    assert messages == snapshot


def test_request_tools_with_system_message_via_conversation_kwarg():
    """Exercise the exact calling convention used by DeepseekV32Renderer
    (passing both `conversation` and `messages` kwargs alongside `tools`)."""
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is the weather in Tokyo?"},
    ]
    tokenizer = get_deepseek_v32_tokenizer(FakeHfTokenizer())

    prompt = tokenizer.apply_chat_template(
        conversation=messages,
        messages=messages,
        tools=_request_tools(),
        tokenize=False,
        thinking=False,
    )

    assert prompt.startswith("<｜begin▁of▁sentence｜>You are helpful.\n\n## Tools")
    assert prompt.count("## Tools") == 1
