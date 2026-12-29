# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Renderer contracts for continues_chat_message, independent of serving."""

import sys
from functools import cache
from types import ModuleType

import pytest
from tokenizers import Tokenizer, models
from transformers import TokenizersBackend

from tests.config_utils import create_test_vllm_config
from vllm.exceptions import VLLMValidationError
from vllm.renderers.inkling_encoding import SPECIAL_TOKEN_SPELLINGS
from vllm.renderers.intellect4_encoding import BOS, TAGS
from vllm.renderers.params import ChatParams, RawChatParams
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.deepseek_v4 import get_deepseek_v4_tokenizer

pytestmark = pytest.mark.skip_global_cleanup

# === Renderer setup ===

_NO_PROMPT = {"add_generation_prompt": False}
_CONTINUE = {"continue_final_message": True}


def _make_tokenizer(*tokens: str) -> TokenizersBackend:
    backend = Tokenizer(models.BPE({"[UNK]": 0}, [], unk_token="[UNK]"))
    backend.add_special_tokens(list(tokens))
    return TokenizersBackend(tokenizer_object=backend, unk_token="[UNK]")


@pytest.fixture(scope="module")
def make_chat_renderer(request):
    @cache
    def _make_renderer(mode, *, model_type=None):
        config = create_test_vllm_config()
        tokenizer = None
        if mode == "inkling":
            config.model_config.hf_config.model_type = model_type or "inkling"
            tokenizer = _make_tokenizer(*SPECIAL_TOKEN_SPELLINGS)
        elif mode == "intellect4":
            tokenizer = _make_tokenizer(BOS, *TAGS)
        elif mode == "deepseek_v4":
            tokenizer = get_deepseek_v4_tokenizer(_make_tokenizer())
        renderer = RENDERER_REGISTRY.load_renderer(mode, config, tokenizer)
        request.addfinalizer(renderer.shutdown)
        return renderer

    return _make_renderer


def _call_continues(renderer, role, kwargs=None, *, template=None):
    messages = [] if role is None else [{"role": role, "content": "prefix"}]
    params = ChatParams(chat_template=template, chat_template_kwargs=kwargs or {})
    return renderer.continues_chat_message(messages, params)


# === Generation prompts and assistant prefixes ===


class TestGenerationPrompt:
    """The base policy reuses the final role only without a generation prompt."""

    @pytest.mark.parametrize("mode", ["hf", "terratorch", "unlimited_ocr2"])
    def test_generation_prompt_controls_continuation(self, make_chat_renderer, mode):
        renderer = make_chat_renderer(mode)
        assert _call_continues(renderer, "user") is False
        assert _call_continues(renderer, "user", _NO_PROMPT) is True
        assert _call_continues(renderer, "assistant", _CONTINUE) is False


class TestClosedTurns:
    """Native encoders that close the last turn never reuse its role."""

    @pytest.mark.parametrize(
        "mode", ["deepseek_v4", "kimi_k3", "qwen4", "intellect4", "inkling"]
    )
    def test_no_generation_prompt_still_starts_new_turn(self, make_chat_renderer, mode):
        renderer = make_chat_renderer(mode)
        assert _call_continues(renderer, "user", _NO_PROMPT) is False
        assert _call_continues(renderer, "assistant", _NO_PROMPT | _CONTINUE) is False

    def test_deepseek_v4_keeps_eos_when_continuing(self, make_chat_renderer):
        renderer = make_chat_renderer("deepseek_v4")
        messages = [
            {"role": "user", "content": "Say hello."},
            {"role": "assistant", "content": "Hello"},
        ]
        params = renderer.resolve_chat_params(
            RawChatParams(
                continue_final_message=True,
                chat_template_kwargs={"enable_thinking": False, "tokenize": False},
            )
        )
        _, prompt = renderer.render_messages(messages, params)
        assert prompt["prompt"].endswith("Hello<｜end▁of▁sentence｜>")

    @pytest.mark.parametrize(
        "mode, error", [("inkling", ValueError), ("intellect4", VLLMValidationError)]
    )
    def test_unsupported_continuation_raises_on_render(
        self, make_chat_renderer, mode, error
    ):
        renderer = make_chat_renderer(mode)
        messages = [{"role": "assistant", "content": "prefix"}]
        params = ChatParams(chat_template_kwargs=_NO_PROMPT | _CONTINUE)
        with pytest.raises(error, match="does not support continue_final_message"):
            renderer.render_messages(messages, params)


class TestAssistantPrefix:
    """Explicit continuation requires a final assistant, even without a prompt."""

    @pytest.mark.parametrize("mode", ["ergo", "mistral"])
    def test_no_prompt_keeps_user_turn_closed(self, make_chat_renderer, mode):
        renderer = make_chat_renderer(mode)
        assert _call_continues(renderer, "user", _NO_PROMPT) is False

    @pytest.mark.parametrize(
        "mode", ["ergo", "mistral", "deepseek_v32", "deepseek_v41"]
    )
    @pytest.mark.parametrize(
        "role, kwargs, expected",
        [
            ("assistant", _NO_PROMPT, False),
            ("assistant", _CONTINUE, True),
            ("assistant", _NO_PROMPT | _CONTINUE, True),
            ("user", _NO_PROMPT | _CONTINUE, False),
            (None, _CONTINUE, False),
        ],
    )
    def test_final_role_controls_explicit_continuation(
        self, make_chat_renderer, mode, role, kwargs, expected
    ):
        renderer = make_chat_renderer(mode)
        assert _call_continues(renderer, role, kwargs) is expected


class TestInkling2:
    """Only Inkling2 can continue a plain assistant string, including empty text."""

    @pytest.mark.parametrize(
        "fields, expected",
        [
            ({"content": ""}, True),
            ({"content": None}, False),
            ({"content": "answer", "reasoning": "plan"}, False),
            ({"content": [{"type": "text", "text": "answer"}]}, False),
        ],
    )
    def test_continuation_requires_plain_assistant_prefix(
        self, make_chat_renderer, fields, expected
    ):
        renderer = make_chat_renderer("inkling", model_type="inkling2")
        messages = [{"role": "assistant", **fields}]
        params = ChatParams(chat_template_kwargs=_CONTINUE)
        assert renderer.continues_chat_message(messages, params) is expected

    @pytest.mark.parametrize("model_type", ["inkling2", "inkling2_loop"])
    def test_text_prefix_requires_explicit_continuation(
        self, make_chat_renderer, model_type
    ):
        renderer = make_chat_renderer("inkling", model_type=model_type)
        assert _call_continues(renderer, "assistant", _CONTINUE) is True
        assert _call_continues(renderer, "assistant", _NO_PROMPT) is False


# === Renderer-specific precedence ===


class TestDeepSeek:
    """V3.2 and V4.1 can leave non-assistant turns open unless V4.1 adds schemas."""

    _TOOLS = [{"type": "function", "function": {"name": "weather"}}]

    @pytest.mark.parametrize("mode", ["deepseek_v32", "deepseek_v41"])
    @pytest.mark.parametrize(
        "role, expected",
        [("user", True), ("developer", True), ("system", True), ("tool", False)],
    )
    def test_no_prompt_continues_only_supported_roles(
        self, make_chat_renderer, mode, role, expected
    ):
        renderer = make_chat_renderer(mode)
        assert _call_continues(renderer, role) is False
        assert _call_continues(renderer, role, _NO_PROMPT) is expected

    @pytest.mark.parametrize(
        "request_has_tools, template_tools, expected",
        [(None, _TOOLS, False), (False, _TOOLS, True), (True, [], False)],
    )
    def test_request_tools_override_template_tools(
        self, make_chat_renderer, request_has_tools, template_tools, expected
    ):
        renderer = make_chat_renderer("deepseek_v41")
        messages = [
            {
                "role": "tool",
                "tool_call_id": "search",
                "content": [{"type": "tool_reference", "name": "weather"}],
            },
            {"role": "user", "content": "Go on."},
        ]
        params = ChatParams(
            chat_template_kwargs=_NO_PROMPT | {"tools": template_tools},
            request_has_tools=request_has_tools,
        )
        assert renderer.continues_chat_message(messages, params) is expected

        messages += [
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": "What next?"},
        ]
        assert renderer.continues_chat_message(messages, params) is True


class TestCohere:
    """A Melody template ID takes priority over a custom chat template."""

    def test_template_id_overrides_custom_template(
        self, make_chat_renderer, monkeypatch
    ):
        # Role selection does not call the optional Melody encoder.
        monkeypatch.setitem(sys.modules, "cohere_melody", ModuleType("cohere_melody"))
        renderer = make_chat_renderer("cohere")
        melody = _NO_PROMPT | {"template_id": "cmd4"}
        assert _call_continues(renderer, "user", _NO_PROMPT) is False
        assert _call_continues(renderer, "user", _NO_PROMPT, template="custom") is True
        assert _call_continues(renderer, "user", melody, template="custom") is False


class TestHYV4:
    """A custom template uses the base policy before native prefill or retry flags."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"raw_last_assistant": True},
            {"fallback_strategy": "reasoning_toolcall_retry"},
        ],
    )
    def test_native_prefill_requires_final_assistant(self, make_chat_renderer, kwargs):
        renderer = make_chat_renderer("hy_v4")
        assert _call_continues(renderer, "assistant", kwargs) is True
        assert _call_continues(renderer, "user", kwargs) is False
        assert (
            _call_continues(renderer, "assistant", kwargs, template="custom") is False
        )

    def test_custom_template_uses_generation_prompt(self, make_chat_renderer):
        renderer = make_chat_renderer("hy_v4")
        assert _call_continues(renderer, "user", _NO_PROMPT) is False
        assert _call_continues(renderer, "user", _NO_PROMPT, template="custom") is True

    def test_native_continuation_overrides_generation_prompt(self, make_chat_renderer):
        renderer = make_chat_renderer("hy_v4")
        assert _call_continues(renderer, "user", _CONTINUE) is True
        assert _call_continues(renderer, "assistant", _NO_PROMPT) is False
