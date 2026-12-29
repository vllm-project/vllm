# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OnlineRenderer tests for chat response roles and tool selection."""

import pytest

from tests.config_utils import create_test_vllm_config
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.exceptions import VLLMValidationError
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.renderers.types import ChatTemplateConfig
from vllm.tokenizers import get_tokenizer

# === Chat response roles ===


@pytest.fixture
def make_online_renderer(request):
    def _make_online_renderer(mode="hf", *, tokenizer=None, model_type=None, **kwargs):
        config = create_test_vllm_config()
        if model_type is not None:
            config.model_config.hf_config.model_type = model_type
        renderer = RENDERER_REGISTRY.load_renderer(mode, config, tokenizer=tokenizer)
        request.addfinalizer(renderer.shutdown)
        return OnlineRenderer(
            config.model_config, renderer, request_logger=None, **kwargs
        )

    return _make_online_renderer


def _call_response_role(online: OnlineRenderer, **kwargs) -> str:
    chat = ChatCompletionRequest(
        messages=[
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "prefix"},
        ],
        **kwargs,
    )
    params = online.parser_chat_params(chat)
    return online.renderer.get_chat_response_role(chat.messages, "bot", params)


class TestChatResponseRole:
    """The renderer decides whether to reuse the last role. Harmony never does."""

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, "bot"),
            ({"add_generation_prompt": False}, "bot"),
            ({"continue_final_message": True}, "assistant"),
        ],
    )
    def test_continuation_selects_last_or_configured_role(
        self, make_online_renderer, kwargs, expected
    ):
        online = make_online_renderer("ergo")
        assert _call_response_role(online, **kwargs) == expected

    def test_harmony_always_uses_configured_role(self, make_online_renderer):
        online = make_online_renderer(model_type="gpt_oss")
        assert _call_response_role(online, add_generation_prompt=False) == "bot"
        assert _call_response_role(online, continue_final_message=True) == "bot"

    def test_continuation_without_parser_preserves_role(self, make_online_renderer):
        online = make_online_renderer("ergo")
        chat = ChatCompletionRequest(
            messages=[{"role": "assistant", "content": "prefix"}],
            continue_final_message=True,
        )
        parser, params = online.prepare_parser(chat)
        assert parser is None
        assert params.continue_final_message
        role = online.renderer.get_chat_response_role(chat.messages, "bot", params)
        assert role == "assistant"

    def test_conflicting_prompt_flags_raise(self):
        with pytest.raises(
            VLLMValidationError, match="continue_final_message.*add_generation_prompt"
        ):
            ChatCompletionRequest(
                messages=[{"role": "assistant", "content": "prefix"}],
                continue_final_message=True,
                add_generation_prompt=True,
            )


# === Effective chat tools ===

_WEATHER_TOOLS = [{"type": "function", "function": {"name": "get_weather"}}]


def _make_tool_request(*, tools=None, **kwargs) -> ChatCompletionRequest:
    chat = ChatCompletionRequest(
        messages=[{"role": "user", "content": "Hello"}], tools=tools, **kwargs
    )
    # The Anthropic converter can assign [] after OpenAI normalizes it to None.
    if tools == []:
        chat.tools = []
    return chat


class TestEffectiveChatTools:
    """Template overrides take priority over request tools and server defaults.

    Request tools override defaults but stay separate from parser kwargs.
    """

    @pytest.mark.parametrize(
        "tool_choice, exclude, has_tools",
        [("none", False, True), ("none", True, False), ("auto", True, True)],
    )
    def test_exclusion_only_applies_to_tool_choice_none(
        self, make_online_renderer, tool_choice, exclude, has_tools
    ):
        online = make_online_renderer(exclude_tools_when_tool_choice_none=exclude)
        chat = _make_tool_request(tools=_WEATHER_TOOLS, tool_choice=tool_choice)
        params = online.parser_chat_params(chat)
        assert params.has_tools is has_tools
        assert "tools" not in params.chat_template_kwargs

    @pytest.mark.parametrize(
        "tools, exclude, defaults, overrides, has_tools",
        [
            (None, False, _WEATHER_TOOLS, None, True),
            ([], False, _WEATHER_TOOLS, None, False),
            (_WEATHER_TOOLS, True, _WEATHER_TOOLS, None, True),
            (_WEATHER_TOOLS, False, [], None, True),
            ([], False, [], _WEATHER_TOOLS, True),
            (_WEATHER_TOOLS, False, _WEATHER_TOOLS, [], False),
        ],
    )
    def test_explicit_tools_override_defaults_even_when_empty(
        self, make_online_renderer, tools, exclude, defaults, overrides, has_tools
    ):
        online = make_online_renderer(exclude_tools_when_tool_choice_none=exclude)
        online.renderer.set_chat_template_config(
            ChatTemplateConfig(default_chat_template_kwargs={"tools": defaults})
        )
        chat = _make_tool_request(
            tools=tools,
            tool_choice="none",
            chat_template_kwargs={"tools": overrides},
        )
        params = online.parser_chat_params(chat)
        assert params.has_tools is has_tools
        expected = defaults if overrides is None else overrides
        assert params.chat_template_kwargs["tools"] == expected

    @pytest.mark.asyncio
    async def test_empty_tools_reach_chat_template(self, make_online_renderer):
        tokenizer = get_tokenizer("openai-community/gpt2")
        online = make_online_renderer(tokenizer=tokenizer)
        online.renderer.set_chat_template_config(
            ChatTemplateConfig(chat_template="{{ 'empty' if tools == [] else 'set' }}")
        )
        result = await online.render_chat(_make_tool_request(tools=[]))
        assert not isinstance(result, ErrorResponse)
        _, (prompt,) = result
        assert tokenizer.decode(prompt["prompt_token_ids"]) == "empty"
