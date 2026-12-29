# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from tests.config_utils import create_test_vllm_config
from vllm.entrypoints.common.offline import OfflineInferenceMixin
from vllm.exceptions import VLLMValidationError
from vllm.renderers.base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import ChatParams, RawChatParams
from vllm.renderers.types import ChatTemplateConfig

_DEFAULT_FLAGS = {"add_generation_prompt": True, "continue_final_message": False}


class TestValidateChatTemplateUntrusted:
    """Without trust, a request-supplied template must be rejected.

    The default `ChatTemplateConfig` must fail closed, and
    the rejection must carry `--trust-request-chat-template` in its
    message so operators know how to fix it.
    """

    @pytest.mark.parametrize("reset_config", [False, True])
    def test_default_config_raises(self, make_renderer, reset_config) -> None:
        renderer = make_renderer()
        if reset_config:
            renderer.set_chat_template_config(
                ChatTemplateConfig(trust_request_chat_template=True)
            )
            renderer.set_chat_template_config(None)
        assert renderer.chat_template_config == ChatTemplateConfig()
        with pytest.raises(VLLMValidationError, match="trust-request-chat-template"):
            renderer.validate_chat_template("template.jinja", None)


class TestValidateChatTemplateEnableThinking:
    """Only booleans and None are valid, even without a custom template."""

    @pytest.mark.parametrize("value", [0, "false"])
    def test_non_boolean_value_raises(self, make_renderer, value) -> None:
        renderer = make_renderer()
        with pytest.raises(VLLMValidationError, match="enable_thinking"):
            renderer.validate_chat_template(None, {"enable_thinking": value})


class TestValidateChatTemplateOverrideConfig:
    """An explicit `template_config` wins over `self.chat_template_config`."""

    def test_explicit_trusted_overrides_untrusted_default(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=ChatTemplateConfig(trust_request_chat_template=False)
        )
        renderer.validate_chat_template(
            "template.jinja",
            None,
            template_config=ChatTemplateConfig(trust_request_chat_template=True),
        )

    def test_explicit_untrusted_overrides_trusted_default(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=ChatTemplateConfig(trust_request_chat_template=True)
        )
        with pytest.raises(VLLMValidationError):
            renderer.validate_chat_template(
                "template.jinja",
                None,
                template_config=ChatTemplateConfig(trust_request_chat_template=False),
            )

    def test_explicit_none_falls_back_to_self(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=ChatTemplateConfig(trust_request_chat_template=True)
        )
        renderer.validate_chat_template("template.jinja", None, template_config=None)


class TestValidateRequestChatTemplateKwargsServerOwned:
    """`HfRenderer` reserves the tokenizer-owned HF names."""

    @pytest.mark.parametrize("kwarg", sorted(HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS))
    def test_each_server_owned_kwarg_raises(self, kwarg: str) -> None:
        with pytest.raises(VLLMValidationError, match=kwarg):
            HfRenderer.validate_request_chat_template_kwargs({kwarg: True})

    def test_non_reserved_kwargs_pass(self) -> None:
        HfRenderer.validate_request_chat_template_kwargs(
            {"foo": 1, "reasoning_effort": "high"}
        )


class TestResolveChatParamsReasoningEffort:
    """Top-level effort takes precedence and is resolved into template kwargs."""

    @pytest.mark.parametrize(("effort", "expected"), [(None, "low"), ("high", "high")])
    def test_top_level_effort_overrides_template_effort_when_set(
        self, effort: str | None, expected: str
    ) -> None:
        request = RawChatParams(
            reasoning_effort=effort,
            chat_template_kwargs={"reasoning_effort": "low"},
        )
        resolved = request.resolve(ChatTemplateConfig())

        kwargs = resolved.get_apply_chat_template_kwargs()
        assert kwargs["reasoning_effort"] == expected
        assert not hasattr(resolved, "reasoning_effort")
        assert request.reasoning_effort == effort


class TestResolveChatParamsTemplate:
    """Empty request templates fall back to the next available template."""

    @pytest.mark.parametrize(
        "requested, nested, expected",
        [
            ("request", "nested", "request"),
            ("request", {}, "request"),
            ("", "nested", "nested"),
            ("", None, "server"),
            ("", "", "server"),
            (None, "", "server"),
            (None, "nested", "nested"),
            (None, "auto", "server"),
            (None, None, "server"),
        ],
    )
    def test_request_before_server_default(self, requested, nested, expected):
        config = ChatTemplateConfig(chat_template="server")
        kwargs = {"chat_template": nested, "foo": "bar", "mode": "auto"}
        request = RawChatParams(chat_template=requested, chat_template_kwargs=kwargs)
        params = request.resolve(config)
        assert params.chat_template == expected
        assert params.get_apply_chat_template_kwargs()["chat_template"] == expected
        assert params.chat_template_kwargs == {"foo": "bar", **_DEFAULT_FLAGS}
        assert kwargs == {"chat_template": nested, "foo": "bar", "mode": "auto"}

    @pytest.mark.parametrize("template", [None, "", "server"])
    def test_nested_default_template_is_fallback(self, template):
        defaults = {"chat_template": "nested", "foo": "bar"}
        config = ChatTemplateConfig(
            chat_template=template, default_chat_template_kwargs=defaults
        )
        assert config.chat_template == ("nested" if template is None else template)
        assert config.default_chat_template_kwargs == {"foo": "bar"}
        params = config.to_chat_params()
        assert params.chat_template == config.chat_template
        assert params.chat_template_kwargs == {"foo": "bar", **_DEFAULT_FLAGS}
        assert defaults == {"chat_template": "nested", "foo": "bar"}

    @pytest.mark.parametrize("template", [None, "{{ messages }}"])
    def test_resolved_params_reject_nested_template(self, template):
        with pytest.raises(ValueError, match="chat_template"):
            ChatParams(chat_template_kwargs={"chat_template": template})

    def test_invalid_nested_template_rejected(self):
        request = RawChatParams(chat_template_kwargs={"chat_template": {}})
        with pytest.raises(VLLMValidationError, match="not a valid chat template type"):
            request.resolve(ChatTemplateConfig())


class TestResolveChatParamsContentFormat:
    """`"auto"` is filled from config; explicit values are preserved."""

    @pytest.mark.parametrize(
        "configured, requested, expected",
        [
            ("auto", "auto", "auto"),
            ("string", "auto", "string"),
            ("string", "openai", "openai"),
        ],
    )
    def test_content_format_precedence(self, configured, requested, expected) -> None:
        config = ChatTemplateConfig(chat_template_content_format=configured)
        resolved = RawChatParams(chat_template_content_format=requested).resolve(config)
        assert resolved.chat_template_content_format == expected

    def test_invalid_request_format_rejected(self) -> None:
        params = RawChatParams(chat_template_content_format="invalid")
        with pytest.raises(ValueError, match="chat_template_content_format"):
            params.resolve(ChatTemplateConfig())


class TestResolveChatParamsGenerationFlags:
    @pytest.mark.parametrize(
        "runner, default", [("generate", True), ("pooling", False)]
    )
    def test_generation_prompt_follows_runner(self, runner, default, request) -> None:
        config = create_test_vllm_config(model_config_kwargs={"runner": runner})
        renderer = HfRenderer(config, tokenizer=None)
        request.addfinalizer(renderer.shutdown)
        params = renderer.resolve_chat_params(RawChatParams())
        assert params.add_generation_prompt is default
        assert params.continue_final_message is False

        override = RawChatParams(
            chat_template_kwargs={"add_generation_prompt": not default}
        )
        params = renderer.resolve_chat_params(override)
        assert params.add_generation_prompt is (not default)

    def test_implicit_generation_prompt(self) -> None:
        resolved = RawChatParams().resolve(ChatTemplateConfig())

        assert isinstance(resolved, ChatParams)
        assert resolved.chat_template_kwargs == _DEFAULT_FLAGS
        assert resolved.add_generation_prompt is True
        assert resolved.continue_final_message is False
        kwargs = resolved.get_apply_chat_template_kwargs()
        assert "chat_template" not in kwargs
        assert kwargs["add_generation_prompt"] is True
        assert kwargs["continue_final_message"] is False

    def test_flags_use_merged_kwargs(self) -> None:
        defaults = {"add_generation_prompt": True, "continue_final_message": True}
        config = ChatTemplateConfig(default_chat_template_kwargs=defaults)
        overrides = {"add_generation_prompt": False, "continue_final_message": None}
        request = RawChatParams(chat_template_kwargs=overrides)
        resolved = request.resolve(config)

        assert resolved.add_generation_prompt is False
        assert resolved.continue_final_message is True
        kwargs = resolved.get_apply_chat_template_kwargs()
        assert kwargs["add_generation_prompt"] is False
        assert kwargs["continue_final_message"] is True
        assert overrides["continue_final_message"] is None

    @pytest.mark.parametrize(
        ("request_flags", "expected"),
        [
            ({"continue_final_message": True}, (False, True)),
            ({"chat_template_kwargs": {"continue_final_message": True}}, (False, True)),
            (
                {
                    "chat_template_kwargs": {"continue_final_message": True},
                    "continue_final_message": False,
                    "add_generation_prompt": True,
                },
                (True, False),
            ),
            (
                {
                    "chat_template_kwargs": {"add_generation_prompt": True},
                    "add_generation_prompt": False,
                },
                (False, False),
            ),
        ],
    )
    def test_generation_flags(self, request_flags, expected) -> None:
        resolved = RawChatParams(**request_flags).resolve(ChatTemplateConfig())
        add_prompt, continue_final = expected
        assert resolved.add_generation_prompt is add_prompt
        assert resolved.continue_final_message is continue_final
        kwargs = resolved.get_apply_chat_template_kwargs()
        assert kwargs["add_generation_prompt"] is add_prompt
        assert kwargs["continue_final_message"] is continue_final

    def test_unset_generation_defaults(self) -> None:
        defaults = {"add_generation_prompt": None, "continue_final_message": None}
        config = ChatTemplateConfig(default_chat_template_kwargs=defaults)
        assert RawChatParams().resolve(config).chat_template_kwargs == _DEFAULT_FLAGS

    @pytest.mark.parametrize(
        "name", ["add_generation_prompt", "continue_final_message"]
    )
    @pytest.mark.parametrize("value", [1, "false", "auto", []])
    @pytest.mark.parametrize("source", ["request", "template", "default"])
    def test_invalid_generation_flag(self, name, value, source) -> None:
        flags = {name: value}
        config = ChatTemplateConfig(
            default_chat_template_kwargs=flags if source == "default" else None
        )
        request = RawChatParams(
            chat_template_kwargs=flags if source == "template" else None,
            **(flags if source == "request" else {}),
        )
        error = f"{name} must be a boolean or null"
        with pytest.raises(VLLMValidationError, match=error):
            request.resolve(config)

    def test_continuation_conflicts_with_server_prompt(self) -> None:
        config = ChatTemplateConfig(
            default_chat_template_kwargs={"add_generation_prompt": True}
        )
        request = RawChatParams(continue_final_message=True)
        with pytest.raises(VLLMValidationError, match="Cannot set both"):
            request.resolve(config)


class TestResolveChatParamsTemplateKwargs:
    """Request kwargs take precedence over caller-provided tools and server defaults."""

    @pytest.mark.parametrize(
        "requested, tools, expected",
        [
            (None, None, [{"name": "server"}]),
            (None, [{"name": "caller"}], [{"name": "caller"}]),
            (None, [], []),
            ([{"name": "request"}], [], [{"name": "request"}]),
            ([], [{"name": "caller"}], []),
        ],
    )
    def test_tools_precedence(self, requested, tools, expected):
        config = ChatTemplateConfig(
            default_chat_template_kwargs={"tools": [{"name": "server"}]}
        )
        raw = RawChatParams(chat_template_kwargs={"tools": requested}, tools=tools)
        resolved = raw.resolve(config)
        assert resolved.chat_template_kwargs == {"tools": expected, **_DEFAULT_FLAGS}
        assert resolved.has_tools is bool(expected)

    def test_explicit_offline_tools_override_template_kwargs(self, make_renderer):
        llm = OfflineInferenceMixin()
        llm.renderer = make_renderer()
        kwargs = {"tools": [{"name": "nested"}]}
        params = llm._resolve_chat_params(chat_template_kwargs=kwargs, tools=[])
        assert params.chat_template_kwargs["tools"] == []
        assert kwargs == {"tools": [{"name": "nested"}]}

    def test_array_kwarg_overrides_config_default(self) -> None:
        config = ChatTemplateConfig(
            default_chat_template_kwargs={"suffix": ["default"]}
        )
        suffix = np.array(["explicit", "override"])
        resolved = RawChatParams(chat_template_kwargs={"suffix": suffix}).resolve(
            config
        )
        assert resolved.chat_template_kwargs["suffix"] is suffix

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(None, True), (False, False)],
        ids=["none_inherits", "false_overrides"],
    )
    def test_request_thinking_flag_overrides_default_when_set(
        self, value: bool | None, expected: bool
    ) -> None:
        config = ChatTemplateConfig(
            default_chat_template_kwargs={"enable_thinking": True}
        )
        raw = RawChatParams(chat_template_kwargs={"enable_thinking": value})
        resolved = raw.resolve(config)
        assert resolved.chat_template_kwargs["enable_thinking"] is expected

    @pytest.mark.parametrize("value", [None, "auto"])
    def test_unset_request_kwarg_dropped_without_defaults(
        self, value: str | None
    ) -> None:
        resolved = RawChatParams(chat_template_kwargs={"mode": value}).resolve(
            ChatTemplateConfig()
        )
        assert resolved.chat_template_kwargs == _DEFAULT_FLAGS
