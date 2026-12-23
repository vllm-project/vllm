# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from vllm.exceptions import VLLMValidationError
from vllm.renderers.base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import ChatParams, RawChatParams
from vllm.renderers.types import ChatTemplateConfig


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
        self, make_renderer, effort: str | None, expected: str
    ) -> None:
        request = RawChatParams(
            reasoning_effort=effort,
            chat_template_kwargs={"reasoning_effort": "low"},
        )
        resolved = make_renderer().resolve_chat_params(request)

        kwargs = resolved.get_apply_chat_template_kwargs()
        assert kwargs["reasoning_effort"] == expected
        assert not hasattr(resolved, "reasoning_effort")
        assert request.reasoning_effort == effort


class TestResolveChatParamsTemplate:
    """Request template beats config template; config fills `None`."""

    @pytest.mark.parametrize(
        "requested, server, nested, expected",
        [
            ("request", "server", "nested", "request"),
            ("request", "server", {}, "request"),
            ("", "server", "nested", ""),
            (None, "server", "nested", "nested"),
            (None, "server", "auto", "server"),
            (None, "server", None, "server"),
            (None, None, "nested", "nested"),
            (None, None, None, None),
        ],
    )
    def test_chat_template_precedence(
        self, make_renderer, requested, server, nested, expected
    ):
        renderer = make_renderer(
            chat_template_config=ChatTemplateConfig(chat_template=server)
        )
        kwargs = {"chat_template": nested, "foo": "bar"}
        request = RawChatParams(chat_template=requested, chat_template_kwargs=kwargs)
        params = renderer.resolve_chat_params(request)
        assert params.chat_template == expected
        assert params.chat_template_kwargs == {"foo": "bar"}
        applied = params.get_apply_chat_template_kwargs()
        if expected is None:
            assert "chat_template" not in applied
        else:
            assert applied["chat_template"] == expected
        assert kwargs == {"chat_template": nested, "foo": "bar"}

    @pytest.mark.parametrize("template", [None, "", "server"])
    def test_nested_default_template_is_fallback(self, make_renderer, template):
        defaults = {"chat_template": "nested", "foo": "bar"}
        config = ChatTemplateConfig(
            chat_template=template, default_chat_template_kwargs=defaults
        )
        renderer = make_renderer(chat_template_config=config)
        params = renderer.resolve_chat_params(RawChatParams())
        assert params.chat_template == ("nested" if template is None else template)
        assert params.chat_template_kwargs == {"foo": "bar"}
        assert defaults == {"chat_template": "nested", "foo": "bar"}

    def test_invalid_nested_template_rejected(self, make_renderer):
        renderer = make_renderer()
        request = RawChatParams(chat_template_kwargs={"chat_template": {}})
        with pytest.raises(VLLMValidationError, match="not a valid chat template type"):
            renderer.resolve_chat_params(request)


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
    def test_content_format_precedence(
        self, make_renderer, configured, requested, expected
    ) -> None:
        renderer = make_renderer(
            chat_template_config=ChatTemplateConfig(
                chat_template_content_format=configured
            )
        )
        resolved = renderer.resolve_chat_params(
            RawChatParams(chat_template_content_format=requested)
        )
        assert resolved.chat_template_content_format == expected

    def test_invalid_request_format_rejected(self, make_renderer) -> None:
        renderer = make_renderer()
        params = RawChatParams(chat_template_content_format="invalid")
        with pytest.raises(ValueError, match="chat_template_content_format"):
            renderer.resolve_chat_params(params)


class TestResolveChatParamsTemplateKwargs:
    """Request kwargs override resolver kwargs and config defaults when set."""

    def test_implicit_flags_do_not_change_template_kwargs(self, make_renderer) -> None:
        request = RawChatParams(chat_template_kwargs=None)
        resolved = make_renderer().resolve_chat_params(request)

        assert isinstance(resolved, ChatParams)
        assert resolved.chat_template_kwargs == {}
        assert resolved.add_generation_prompt is True
        assert resolved.continue_final_message is False
        kwargs = resolved.get_apply_chat_template_kwargs()
        assert "add_generation_prompt" not in kwargs
        assert "continue_final_message" not in kwargs

    def test_flags_use_merged_kwargs(self, make_renderer) -> None:
        defaults = {"add_generation_prompt": True, "continue_final_message": True}
        config = ChatTemplateConfig(default_chat_template_kwargs=defaults)
        renderer = make_renderer(chat_template_config=config)
        overrides = {"add_generation_prompt": False, "continue_final_message": None}
        request = RawChatParams(chat_template_kwargs=overrides)
        resolved = renderer.resolve_chat_params(request)

        assert resolved.add_generation_prompt is False
        assert resolved.continue_final_message is True
        kwargs = resolved.get_apply_chat_template_kwargs()
        assert kwargs["add_generation_prompt"] is False
        assert kwargs["continue_final_message"] is True
        assert overrides["continue_final_message"] is None

    def test_template_kwargs_precedence(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=ChatTemplateConfig(
                default_chat_template_kwargs={"a": "server", "b": "server"}
            )
        )
        resolved = renderer.resolve_chat_params(
            RawChatParams(chat_template_kwargs={"c": "request"}),
            template_kwargs={"b": "resolver", "c": "resolver"},
        )
        assert resolved.chat_template_kwargs == {
            "a": "server",
            "b": "resolver",
            "c": "request",
        }

    @pytest.mark.parametrize("template", [None, "{{ messages }}"])
    def test_template_kwargs_reject_chat_template(self, make_renderer, template):
        renderer = make_renderer()
        with pytest.raises(ValueError, match="template_kwargs.*chat_template"):
            renderer.resolve_chat_params(
                RawChatParams(), template_kwargs={"chat_template": template}
            )

    def test_array_kwarg_overrides_config_default(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=ChatTemplateConfig(
                default_chat_template_kwargs={"suffix": ["default"]}
            )
        )
        suffix = np.array(["explicit", "override"])
        resolved = renderer.resolve_chat_params(
            RawChatParams(chat_template_kwargs={"suffix": suffix})
        )
        assert resolved.chat_template_kwargs["suffix"] is suffix

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(None, True), (False, False)],
        ids=["none_inherits", "false_overrides"],
    )
    def test_request_thinking_flag_overrides_default_when_set(
        self, make_renderer, value: bool | None, expected: bool
    ) -> None:
        renderer = make_renderer(
            chat_template_config=ChatTemplateConfig(
                default_chat_template_kwargs={"enable_thinking": True}
            )
        )
        resolved = renderer.resolve_chat_params(
            RawChatParams(chat_template_kwargs={"enable_thinking": value})
        )
        assert resolved.chat_template_kwargs["enable_thinking"] is expected

    @pytest.mark.parametrize("value", [None, "auto"])
    def test_unset_request_kwarg_dropped_without_defaults(
        self, make_renderer, value: str | None
    ) -> None:
        renderer = make_renderer()
        resolved = renderer.resolve_chat_params(
            RawChatParams(chat_template_kwargs={"mode": value})
        )
        assert resolved.chat_template_kwargs == {}
