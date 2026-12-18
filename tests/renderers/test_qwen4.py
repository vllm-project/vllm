# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
from dataclasses import dataclass, field
from typing import Any, cast

import pytest

from vllm.exceptions import VLLMValidationError
from vllm.inputs import TokensPrompt
from vllm.renderers import ChatParams
from vllm.renderers.qwen4 import Qwen4Renderer, _reorder_tool_results
from vllm.tokenizers.hf import ThreadSafeHFTokenizerMixin


class StubTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.conversations: list[list[dict[str, Any]]] = []

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt=True,
        tokenize=False,
        return_dict=False,
        enable_thinking=None,
        reasoning_effort=None,
        preserve_thinking=True,
        **kwargs,
    ) -> list[int]:
        self.conversations.append(conversation)
        call = dict(
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            return_dict=return_dict,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        self.calls.append(
            {key: value for key, value in call.items() if value is not None} | kwargs
        )
        return [7, 8, 9]


class PooledStubTokenizer(StubTokenizer, ThreadSafeHFTokenizerMixin):
    def apply_chat_template(self, *args, **kwargs) -> list[int]:
        return super().apply_chat_template(*args, **kwargs)


@dataclass(slots=True)
class MockHFConfig:
    model_type: str = "qwen4_exp"


@dataclass(slots=True)
class MockModelConfig:
    runner_type: str = "generate"
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    multimodal_config: Any = None
    hf_config: MockHFConfig = field(default_factory=MockHFConfig)
    allowed_local_media_path: str = ""
    allowed_media_domains: Any = None
    enable_prompt_embeds: bool = False
    renderer_num_workers: int = 1


@dataclass(slots=True)
class MockParallelConfig:
    _api_process_rank: int = 0


@dataclass(slots=True)
class MockVllmConfig:
    model_config: MockModelConfig
    parallel_config: MockParallelConfig


def _make_renderer(tokenizer: StubTokenizer) -> Qwen4Renderer:
    config = MockVllmConfig(MockModelConfig(), MockParallelConfig())
    return Qwen4Renderer(config, tokenizer)


def test_apply_chat_template_uses_native_token_ids():
    tokenizer = StubTokenizer()
    renderer = _make_renderer(tokenizer)
    tools = [{"type": "function", "function": {"name": "search"}}]
    params = ChatParams(
        chat_template_kwargs={
            "tools": tools,
            "tokenize": False,
            "continue_final_message": False,
        }
    )

    token_ids = renderer._apply_chat_template(
        [{"role": "user", "content": "hi"}], params
    )

    assert token_ids == [7, 8, 9]
    kwargs = tokenizer.calls[-1]
    assert kwargs["tokenize"] is True
    assert kwargs["return_dict"] is False
    assert kwargs["tools"] == tools
    assert "chat_template" not in kwargs
    assert "continue_final_message" not in kwargs


def test_apply_chat_template_maps_standard_reasoning_none():
    tokenizer = StubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={
            "reasoning_effort": "none",
            "enable_thinking": False,
            "documents": [],
        }
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["reasoning_effort"] == "off"
    assert kwargs["enable_thinking"] is False
    assert "documents" not in kwargs


def test_apply_chat_template_accepts_thinking_alias_and_filters_unknown_kwargs():
    tokenizer = StubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={"thinking": False, "unsupported": "ignored"}
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["enable_thinking"] is False
    assert "thinking" not in kwargs
    assert "unsupported" not in kwargs


def test_apply_chat_template_uses_native_signature_through_pool_wrapper():
    tokenizer = PooledStubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={
            "reasoning_effort": "low",
            "enable_thinking": True,
            "add_generation_prompt": False,
        }
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["enable_thinking"] is True
    assert kwargs["add_generation_prompt"] is False


def test_apply_chat_template_rejects_jinja_chat_template():
    renderer = _make_renderer(StubTokenizer())
    params = ChatParams(chat_template_kwargs={"chat_template": "{{ messages }}"})
    with pytest.raises(VLLMValidationError, match="Qwen4"):
        renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)


def test_tool_result_reordering_happens_before_media_collection():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "function": {"name": "first", "arguments": "{}"}},
                {"id": "b", "function": {"name": "second", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "image-b"},
        {"role": "tool", "tool_call_id": "a", "content": "image-a"},
    ]

    normalized = _reorder_tool_results(messages)

    assert [message["content"] for message in normalized[1:]] == [
        "image-a",
        "image-b",
    ]


def test_sync_and_async_render_return_native_token_ids():
    messages = [{"role": "user", "content": "hi"}]
    for render in ("sync", "async"):
        tokenizer = StubTokenizer()
        renderer = _make_renderer(tokenizer)
        if render == "sync":
            _, prompt = renderer.render_messages(messages, ChatParams())
        else:
            _, prompt = asyncio.run(
                renderer.render_messages_async(messages, ChatParams())
            )
        assert prompt == {"prompt_token_ids": [7, 8, 9]}
        assert tokenizer.conversations == [
            [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        ]


def test_render_keeps_native_tool_parts():
    # The native encoder tokenizes each tool-result part separately, so
    # Jinja-oriented joining must not run.
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-a",
                    "type": "function",
                    "function": {"name": "f", "arguments": '{"x": 1}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-a",
            "content": [
                {"type": "text", "text": "foo"},
                {"type": "text", "text": "bar"},
            ],
        },
    ]
    for render in ("sync", "async"):
        tokenizer = StubTokenizer()
        renderer = _make_renderer(tokenizer)
        if render == "sync":
            renderer.render_messages(messages, ChatParams())
        else:
            asyncio.run(renderer.render_messages_async(messages, ChatParams()))
        _, _, tool = tokenizer.conversations[-1]
        assert tool["content"] == [
            {"type": "text", "text": "foo"},
            {"type": "text", "text": "bar"},
        ]


@pytest.mark.parametrize("arguments", ["{not json", "[1, 2]", ""])
def test_render_coerces_replayed_malformed_tool_arguments(arguments):
    # Replayed model output renders best-effort instead of failing every later
    # turn; the native encoder would reject these strings.
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-a",
                    "type": "function",
                    "function": {"name": "f", "arguments": arguments},
                }
            ],
        },
    ]
    tokenizer = StubTokenizer()
    _make_renderer(tokenizer).render_messages(messages, ChatParams())
    _, assistant = tokenizer.conversations[-1]
    assert assistant["tool_calls"][0]["function"]["arguments"] == {}


class Qwen4ProtocolStubTokenizer(StubTokenizer):
    """Minimal Qwen4 native encoder emitting real turn/think control token IDs."""

    IM_START = 256
    IM_END = 257
    THINK_OPEN = 260
    THINK_CLOSE = 261
    NEWLINE = 10
    TOOL_CALL = 258

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        special = {
            "<|im_start|>": [self.IM_START],
            "<|im_end|>": [self.IM_END],
            "<think>": [self.THINK_OPEN],
            "</think>": [self.THINK_CLOSE],
            "\n": [self.NEWLINE],
        }
        if text in special:
            return list(special[text])
        return [ord(ch) for ch in text]

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt=True,
        tokenize=False,
        return_dict=False,
        enable_thinking=None,
        reasoning_effort=None,
        preserve_thinking=True,
        **kwargs,
    ) -> list[int]:
        super().apply_chat_template(
            conversation,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            return_dict=return_dict,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
            **kwargs,
        )
        ids: list[int] = []
        for msg in conversation:
            role = msg["role"]
            ids.append(self.IM_START)
            if role == "assistant":
                ids.append(self.THINK_OPEN)
                reasoning = msg.get("reasoning") or msg.get("reasoning_content")
                if reasoning:
                    ids.extend(self.encode(reasoning, add_special_tokens=False))
                ids.append(self.THINK_CLOSE)
            content = msg.get("content")
            if isinstance(content, str):
                ids.extend(self.encode(content, add_special_tokens=False))
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        ids.extend(self.encode(part["text"], add_special_tokens=False))
            if role == "assistant" and msg.get("tool_calls"):
                ids.append(self.TOOL_CALL)
            ids.extend([self.IM_END, self.NEWLINE])
        if add_generation_prompt:
            ids.extend([self.IM_START, self.THINK_OPEN])
        return ids


class NativeContinueStubTokenizer(Qwen4ProtocolStubTokenizer):
    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt=True,
        tokenize=False,
        return_dict=False,
        enable_thinking=None,
        reasoning_effort=None,
        preserve_thinking=True,
        *,
        continue_final_message=False,
        **kwargs,
    ) -> list[int]:
        ids = super().apply_chat_template(
            conversation,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            return_dict=return_dict,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
            continue_final_message=continue_final_message,
            **kwargs,
        )
        if continue_final_message:
            return ids[:-2]
        return ids


@pytest.mark.parametrize(
    ("assistant_msg", "expected_tail"),
    [
        (
            {"role": "assistant", "reasoning": "ok", "content": ""},
            [
                Qwen4ProtocolStubTokenizer.THINK_OPEN,
                ord("o"),
                ord("k"),
                Qwen4ProtocolStubTokenizer.THINK_CLOSE,
            ],
        ),
        (
            {"role": "assistant", "reasoning": "ok", "content": "ans"},
            [
                Qwen4ProtocolStubTokenizer.THINK_OPEN,
                ord("o"),
                ord("k"),
                Qwen4ProtocolStubTokenizer.THINK_CLOSE,
                ord("a"),
                ord("n"),
                ord("s"),
            ],
        ),
        (
            {"role": "assistant", "content": "ans"},
            [
                Qwen4ProtocolStubTokenizer.THINK_OPEN,
                Qwen4ProtocolStubTokenizer.THINK_CLOSE,
                ord("a"),
                ord("n"),
                ord("s"),
            ],
        ),
    ],
)
def test_continue_final_message_leaves_assistant_turn_open(
    assistant_msg, expected_tail
):
    messages = [{"role": "user", "content": "hi"}, assistant_msg]
    params = ChatParams(
        chat_template_kwargs={
            "continue_final_message": True,
            "add_generation_prompt": False,
        }
    )
    for render in ("sync", "async"):
        tokenizer = Qwen4ProtocolStubTokenizer()
        renderer = _make_renderer(tokenizer)
        if render == "sync":
            _, prompt = renderer.render_messages(messages, params)
        else:
            _, prompt = asyncio.run(renderer.render_messages_async(messages, params))
        token_ids = cast(TokensPrompt, prompt)["prompt_token_ids"]
        assert token_ids[-len(expected_tail) :] == expected_tail
        assert token_ids[-1] != Qwen4ProtocolStubTokenizer.IM_END
        assert tokenizer.calls[-1]["add_generation_prompt"] is False


def test_continue_final_message_keeps_thinking_open_for_reasoning_only():
    tokenizer = Qwen4ProtocolStubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(chat_template_kwargs={"continue_final_message": True})
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning": "step1", "content": None},
    ]

    _, prompt = renderer.render_messages(messages, params)
    token_ids = cast(TokensPrompt, prompt)["prompt_token_ids"]
    expected_tail = [
        Qwen4ProtocolStubTokenizer.THINK_OPEN,
        *[ord(ch) for ch in "step1"],
    ]
    assert token_ids[-len(expected_tail) :] == expected_tail
    assert Qwen4ProtocolStubTokenizer.THINK_CLOSE not in token_ids
    assert tokenizer.calls[-1]["add_generation_prompt"] is False


def test_continue_final_message_keeps_think_closed_when_tool_calls_present():
    tokenizer = Qwen4ProtocolStubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(chat_template_kwargs={"continue_final_message": True})
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "reasoning": "plan",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                }
            ],
        },
    ]

    _, prompt = renderer.render_messages(messages, params)
    token_ids = cast(TokensPrompt, prompt)["prompt_token_ids"]
    assert token_ids[-2:] == [
        Qwen4ProtocolStubTokenizer.THINK_CLOSE,
        Qwen4ProtocolStubTokenizer.TOOL_CALL,
    ]


def test_continue_final_message_validation_errors():
    renderer = _make_renderer(Qwen4ProtocolStubTokenizer())

    # Rejects conflict with add_generation_prompt=True.
    with pytest.raises(VLLMValidationError, match="Cannot set both"):
        renderer.render_messages(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ans"},
            ],
            ChatParams(
                chat_template_kwargs={
                    "continue_final_message": True,
                    "add_generation_prompt": True,
                }
            ),
        )

    # Rejects non-assistant final message and empty conversation.
    params = ChatParams(chat_template_kwargs={"continue_final_message": True})
    with pytest.raises(VLLMValidationError, match="not from the assistant"):
        renderer.render_messages([{"role": "user", "content": "hi"}], params)
    with pytest.raises(VLLMValidationError, match="not from the assistant"):
        renderer._apply_chat_template([], params)

    # Rejects unexpected output without <|im_end|> terminator.
    class BadTerminatorTokenizer(Qwen4ProtocolStubTokenizer):
        def apply_chat_template(self, *args, **kwargs) -> list[int]:
            return [1, 2, 3]

    bad_renderer = _make_renderer(BadTerminatorTokenizer())
    with pytest.raises(VLLMValidationError, match="turn terminator"):
        bad_renderer.render_messages(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ans"},
            ],
            params,
        )


def test_continue_final_message_forwards_when_tokenizer_supports_it():
    tokenizer = NativeContinueStubTokenizer()
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={
            "continue_final_message": True,
            "add_generation_prompt": False,
        }
    )
    _, prompt = renderer.render_messages(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ans"},
        ],
        params,
    )
    assert tokenizer.calls[-1]["continue_final_message"] is True
    assert tokenizer.calls[-1]["add_generation_prompt"] is False
    assert cast(TokensPrompt, prompt)["prompt_token_ids"][-3:] == [
        ord("a"),
        ord("n"),
        ord("s"),
    ]
