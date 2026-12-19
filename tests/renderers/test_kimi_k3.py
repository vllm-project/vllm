# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, TokenizersBackend

from tests.utils import RemoteLaunchRenderServer
from vllm.config import DeviceConfig, ModelConfig, VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.renderers import ChatParams
from vllm.renderers.kimi_k3 import KimiK3Renderer, _merge_k3_media_io_kwargs
from vllm.renderers.registry import RENDERER_REGISTRY, renderer_from_config
from vllm.tokenizers.registry import TokenizerRegistry


class StubTokenizer:
    """Stands in for the model's TikTokenTokenizer.

    Records the kwargs it is called with and returns fixed token ids, so tests
    can assert how the renderer drives `apply_chat_template` without the real
    (git-LFS) tiktoken vocabulary.
    """

    def __init__(self, token_ids: list[int]) -> None:
        self.token_ids = token_ids
        self.calls: list[dict[str, Any]] = []
        self.conversations: list[list[dict[str, Any]]] = []

    def apply_chat_template(self, conversation, **kwargs) -> list[int]:
        self.conversations.append(conversation)
        self.calls.append(kwargs)
        return list(self.token_ids)


class XtmlTokenizer(StubTokenizer):
    """Renders messages like K3's encoder, one token id per character."""

    def __init__(self) -> None:
        super().__init__([])

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(ch) for ch in text]

    def apply_chat_template(self, conversation, **kwargs) -> list[int]:
        super().apply_chat_template(conversation, **kwargs)
        thinking = kwargs.get("thinking", True)
        # The tokenizer defaults thinking_effort to "max".
        text = "<effort>" if kwargs.get("thinking_effort", "max") else ""
        tool_calls = None
        for message in conversation:
            role = message["role"]
            if role == "tool" and "tool" not in message and not tool_calls:
                raise ValueError("Kimi K3 tool messages need a resolvable tool name")
            body = message["content"]
            if not isinstance(body, str):
                body = "".join(part["text"] for part in body)
            if role == "assistant":
                tool_calls = message.get("tool_calls")
                reasoning = message.get("reasoning_content") or ""
                body = f"<|open|>response<|sep|>{body}<|close|>response<|sep|>"
                if thinking:
                    body = f"<|open|>think<|sep|>{reasoning}<|close|>think<|sep|>{body}"
                if tool_calls:
                    body += "<|open|>tools<|sep|><|close|>tools<|sep|>"
            text += f'<|open|>message role="{role}"<|sep|>{body}'
            text += "<|close|>message<|sep|><|end_of_msg|>"
        if kwargs.get("tool_choice"):
            text += "<tool-choice>"
        if kwargs.get("add_generation_prompt", True):
            text += '<|open|>message role="assistant"<|sep|><|open|>think<|sep|>'
        return self.encode(text)


@dataclass(slots=True)
class MockHFConfig:
    model_type: str = "kimi_k3"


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


def _make_renderer(
    tokenizer: StubTokenizer, model_type: str = "kimi_k3"
) -> KimiK3Renderer:
    model_config = MockModelConfig(hf_config=MockHFConfig(model_type=model_type))
    config = MockVllmConfig(model_config, MockParallelConfig())
    return KimiK3Renderer(config, tokenizer)


def test_kimi_k3_registered():
    assert RENDERER_REGISTRY.load_renderer_cls("kimi_k3").__name__ == "KimiK3Renderer"
    assert (
        TokenizerRegistry.load_tokenizer_cls("kimi_k3").__name__ == "CachedHfTokenizer"
    )


@pytest.fixture
def model_with_jinja_template(tmp_path: Path) -> str:
    LlamaConfig(max_position_embeddings=32, vocab_size=4).save_pretrained(tmp_path)
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(
            WordLevel(
                {"[UNK]": 0, "<s>": 1, "</s>": 2, "rendered": 3}, unk_token="[UNK]"
            )
        ),
        unk_token="[UNK]",
        bos_token="<s>",
        eos_token="</s>",
        chat_template="{{ 'rendered' }}",
    )
    tokenizer.save_pretrained(tmp_path)
    return str(tmp_path)


def test_kimi_k3_sync_render_rejects_jinja_fallback(model_with_jinja_template):
    config = VllmConfig(
        model_config=ModelConfig(
            model=model_with_jinja_template, tokenizer_mode="kimi_k3"
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    renderer = renderer_from_config(config)
    try:
        with pytest.raises(VLLMValidationError, match="requires native chat encoding"):
            renderer.render_messages([{"role": "user", "content": "hi"}], ChatParams())
    finally:
        renderer.shutdown()


def test_kimi_k3_render_server_rejects_jinja_fallback(model_with_jinja_template):
    args = ["--tokenizer-mode", "kimi_k3"]
    with RemoteLaunchRenderServer(model_with_jinja_template, args) as server:
        response = httpx.post(
            server.url_for("v1/chat/completions/render"),
            json={"messages": [{"role": "user", "content": "hi"}]},
            timeout=10,
        )

    assert response.status_code == 400, response.text
    assert "requires native chat encoding" in response.json()["error"]["message"]


def test_k3_media_io_defaults_preserve_original_mode():
    # Default: K3 keeps the original image mode (no background flattening).
    assert _merge_k3_media_io_kwargs(None) == {"image": {"image_mode": None}}

    # Server-/request-level values take precedence over the K3 default.
    assert _merge_k3_media_io_kwargs({"image": {"image_mode": "RGB"}}) == {
        "image": {"image_mode": "RGB"}
    }

    # Unrelated image kwargs are merged with the default.
    assert _merge_k3_media_io_kwargs(
        {"image": {"rgba_background_color": (0, 0, 0)}}
    ) == {"image": {"image_mode": None, "rgba_background_color": (0, 0, 0)}}


def test_apply_chat_template_forces_tokenize_and_pins_return_dict():
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    tools = [{"type": "function", "function": {"name": "search"}}]
    params = ChatParams(
        chat_template_kwargs={"tools": tools, "tokenize": False, "thinking": True}
    )

    token_ids = renderer._apply_chat_template(
        [{"role": "user", "content": "hi"}], params
    )

    assert token_ids == [7, 8, 9]
    kwargs = tokenizer.calls[-1]
    # tokenize is forced on even though the request asked for False, so K3 keeps
    # the special-vs-ordinary token distinction instead of re-tokenizing a string.
    assert kwargs["tokenize"] is True
    # return_dict is pinned False so we always get a flat list of ids.
    assert kwargs["return_dict"] is False
    assert kwargs["tools"] == tools
    assert kwargs["thinking"] is True


def test_apply_chat_template_translates_standard_thinking_kwargs():
    # Standard enable_thinking/reasoning_effort kwargs must be translated
    # to K3's native thinking/thinking_effort.
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={"enable_thinking": False, "reasoning_effort": "none"}
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["thinking"] is False
    assert "thinking_effort" not in kwargs
    assert "enable_thinking" not in kwargs
    assert "reasoning_effort" not in kwargs


def test_apply_chat_template_reports_encoder_assertion_as_validation_error():
    """An effort the checkpoint's encoder asserts on is a client error."""

    class AssertingTokenizer(StubTokenizer):
        def apply_chat_template(self, conversation, **kwargs) -> list[int]:
            raise AssertionError("Unsupported thinking_effort='medium'")

    renderer = _make_renderer(AssertingTokenizer([]), model_type="kimi_k31")
    params = ChatParams(chat_template_kwargs={"reasoning_effort": "medium"})

    with pytest.raises(VLLMValidationError, match="Unsupported thinking_effort"):
        renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)


@pytest.mark.parametrize("reasoning_effort", ["low", "high", "max"])
def test_apply_chat_template_translates_supported_reasoning_effort(
    reasoning_effort: str,
):
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(chat_template_kwargs={"reasoning_effort": reasoning_effort})

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["thinking_effort"] == reasoning_effort
    assert "reasoning_effort" not in kwargs


@pytest.mark.parametrize("reasoning_effort", ["minimal", "medium", "xhigh"])
def test_apply_chat_template_rejects_unsupported_reasoning_effort(
    reasoning_effort: str,
):
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(chat_template_kwargs={"reasoning_effort": reasoning_effort})

    with pytest.raises(VLLMValidationError, match="thinking_effort") as exc_info:
        renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    assert exc_info.value.parameter == "thinking_effort"
    assert exc_info.value.value == reasoning_effort
    assert tokenizer.calls == []


@pytest.mark.parametrize("effort_key", ["reasoning_effort", "thinking_effort"])
def test_apply_chat_template_accepts_medium_effort_for_k31(effort_key: str):
    # K3.1's encoder accepts `medium`, which K3's rejects.
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer, model_type="kimi_k31")
    params = ChatParams(chat_template_kwargs={effort_key: "medium"})

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    assert tokenizer.calls[-1]["thinking_effort"] == "medium"


@pytest.mark.parametrize("thinking_effort", ["none", "minimal", "xhigh"])
def test_apply_chat_template_rejects_unsupported_k31_thinking_effort(
    thinking_effort: str,
):
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer, model_type="kimi_k31")
    params = ChatParams(chat_template_kwargs={"thinking_effort": thinking_effort})

    with pytest.raises(VLLMValidationError, match="thinking_effort") as exc_info:
        renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    assert exc_info.value.value == thinking_effort
    assert tokenizer.calls == []


def test_apply_chat_template_validates_canonical_native_thinking_effort():
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={
            "thinking_effort": "low",
            "reasoning_effort": "medium",
        }
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    assert tokenizer.calls[-1]["thinking_effort"] == "low"


@pytest.mark.parametrize("thinking_effort", ["none", "minimal", "medium", "xhigh"])
def test_apply_chat_template_rejects_unsupported_native_thinking_effort(
    thinking_effort: str,
):
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(chat_template_kwargs={"thinking_effort": thinking_effort})

    with pytest.raises(VLLMValidationError, match="thinking_effort") as exc_info:
        renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    assert exc_info.value.parameter == "thinking_effort"
    assert exc_info.value.value == thinking_effort
    assert tokenizer.calls == []


def test_apply_chat_template_native_k3_kwargs_take_precedence():
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={
            "thinking": True,
            "enable_thinking": False,
            "thinking_effort": "low",
            "reasoning_effort": "high",
        }
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["thinking"] is True
    assert kwargs["thinking_effort"] == "low"


def test_apply_chat_template_adds_k3_api_metadata():
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    response_format = {"type": "json_object"}
    params = ChatParams(
        tool_choice="required",
        response_format=response_format,
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["tool_choice"] == "required"
    assert kwargs["response_format"] == response_format


def test_apply_chat_template_auto_tool_choice_keeps_template_kwarg():
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={"tool_choice": "required"},
        tool_choice="auto",
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    assert tokenizer.calls[-1]["tool_choice"] == "required"


def test_apply_chat_template_omits_tool_choice_without_tools():
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)

    renderer._apply_chat_template(
        [{"role": "user", "content": "hi"}], ChatParams(tool_choice=None)
    )

    assert "tool_choice" not in tokenizer.calls[-1]


_OPEN_THINK = "<|open|>think<|sep|>Short."
_OPEN_REPLY = "<|open|>response<|sep|>Conclusion: "


@pytest.mark.parametrize(
    ("reasoning", "content", "tail"),
    [
        ("Short.", "Conclusion: ", _OPEN_THINK + "<|close|>think<|sep|>" + _OPEN_REPLY),
        # No reply to continue: the reasoning is continued instead.
        ("Short.", "", _OPEN_THINK),
        # No reasoning: the reply is continued without a think channel.
        (None, "Conclusion: ", _OPEN_REPLY),
    ],
    ids=["reasoning_and_reply", "reasoning", "reply"],
)
def test_continue_final_message_leaves_the_final_message_open(reasoning, content, tail):
    """K3's encoder ignores continue_final_message and closes every message.
    The open shapes follow the prompt token counts of Moonshot's partial mode."""
    renderer = _make_renderer(XtmlTokenizer())
    params = ChatParams(
        chat_template_kwargs={
            "add_generation_prompt": True,
            "continue_final_message": True,
        },
        tool_choice="required",
    )
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": content, "reasoning": reasoning},
    ]

    _, prompt = renderer.render_messages(messages, params)

    expected = (
        '<effort><|open|>message role="user"<|sep|>hi<|close|>message<|sep|>'
        '<|end_of_msg|><tool-choice><|open|>message role="assistant"<|sep|>' + tail
    )
    assert prompt == {"prompt_token_ids": [ord(ch) for ch in expected]}


_TOOL_CALL_MESSAGE = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "id": "call_0",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"},
        }
    ],
}


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": "hi"}],
        [_TOOL_CALL_MESSAGE],
        # The encoder names this tool message from the call before it, so it
        # cannot render the message alone.
        [
            _TOOL_CALL_MESSAGE,
            {"role": "tool", "tool_call_id": "unknown", "content": "result"},
        ],
    ],
    ids=["user", "tool_calls", "tool"],
)
def test_continue_final_message_rejects_a_message_it_cannot_continue(messages):
    renderer = _make_renderer(XtmlTokenizer())
    params = ChatParams(chat_template_kwargs={"continue_final_message": True})

    with pytest.raises(VLLMValidationError) as exc_info:
        renderer.render_messages(messages, params)

    assert exc_info.value.parameter == "continue_final_message"


def test_render_messages_returns_token_prompt():
    renderer = _make_renderer(StubTokenizer([1, 2, 3]))

    conversation, prompt = renderer.render_messages(
        [{"role": "user", "content": "hi"}], ChatParams()
    )

    assert prompt == {"prompt_token_ids": [1, 2, 3]}
    assert "multi_modal_data" not in prompt
    assert conversation[0]["role"] == "user"


@pytest.mark.asyncio
async def test_render_messages_keeps_text_parts_separate():
    """K3's encoder joins text parts with no separator, like the checkpoint's
    and the Rust frontend's rendering, so they must not arrive pre-joined."""
    tokenizer = StubTokenizer([1, 2, 3])
    renderer = _make_renderer(tokenizer)
    parts = [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}]
    messages = [
        {"role": "user", "content": parts},
        {
            "role": "assistant",
            "content": None,
            "refusal": "I cannot help.",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "content": [{**part, "type": "input_text"} for part in parts],
        },
    ]

    renderer.render_messages(messages, ChatParams())
    await renderer.render_messages_async(messages, ChatParams())

    for conversation in tokenizer.conversations:
        assert [message["content"] for message in conversation] == [
            parts,
            [{"type": "text", "text": "I cannot help."}],
            parts,
        ]


def test_render_messages_derives_private_xtml_tool_attrs():
    tokenizer = StubTokenizer([1, 2, 3])
    renderer = _make_renderer(tokenizer)

    conversation, _ = renderer.render_messages(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "lookup:0",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    },
                    {
                        "id": "lookup:1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "lookup:1",
                "tool": "client-supplied-name",
                "index": 99,
                "content": "second",
            },
            {
                "role": "tool",
                "tool_call_id": "lookup:0",
                "content": "first",
            },
        ],
        ChatParams(),
    )

    assert [message["content"] for message in conversation[1:]] == [
        "first",
        "second",
    ]
    # ``tool`` and ``index`` are Kimi-K3 XTML attributes the renderer adds to
    # resolved tool messages; ``ConversationMessage`` does not declare them.
    assert conversation[1].get("tool") == "lookup"
    assert conversation[1].get("index") == 1
    assert conversation[2].get("tool") == "lookup"
    assert conversation[2].get("index") == 2
    assert tokenizer.conversations[-1] == conversation


def test_render_messages_ignores_client_supplied_xtml_tool_attrs():
    tokenizer = StubTokenizer([1, 2, 3])
    renderer = _make_renderer(tokenizer)

    conversation, _ = renderer.render_messages(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "lookup:0",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "unknown",
                "tool": "lookup",
                "index": 1,
                "content": "result",
            },
        ],
        ChatParams(),
    )

    assert "tool" not in conversation[1]
    assert "index" not in conversation[1]


@pytest.mark.asyncio
async def test_render_messages_async_returns_token_prompt():
    renderer = _make_renderer(StubTokenizer([4, 5]))

    conversation, prompt = await renderer.render_messages_async(
        [{"role": "user", "content": "hi"}], ChatParams()
    )

    assert prompt == {"prompt_token_ids": [4, 5]}
    assert conversation[0]["role"] == "user"
