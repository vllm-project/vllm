# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.exceptions import VLLMValidationError
from vllm.renderers.base import (
    SERVER_OWNED_CHAT_TEMPLATE_KWARGS,
    BaseRenderer,
)
from vllm.renderers.params import ChatParams
from vllm.renderers.types import ChatTemplateConfig, MultiModalRequestPolicy

# === Stub renderers =======================================================


class _BaseStubRenderer(BaseRenderer):
    """Minimal `BaseRenderer` bypassing the heavy `VllmConfig` setup.

    Only the handful of attributes touched by the helpers under test are
    seeded so we can exercise the pure logic in isolation.
    """

    def __init__(self, chat_template_config=None, mm_request_policy=None):
        self.chat_template_config = chat_template_config
        self.mm_request_policy = mm_request_policy or MultiModalRequestPolicy()

    def render_messages(self, messages, params):  # pragma: no cover - trivial
        return [], {}


class _ServerOwnedStubRenderer(_BaseStubRenderer):
    """Stub renderer with the default server-owned kwarg set installed."""

    _server_owned_chat_template_kwargs = SERVER_OWNED_CHAT_TEMPLATE_KWARGS


# === Factories ============================================================


def _make_config(**overrides):
    return ChatTemplateConfig(**overrides)


def _make_chat_params(
    *,
    chat_template=None,
    chat_template_content_format="auto",
    chat_template_kwargs=None,
    reasoning_effort=None,
    mm_processor_kwargs=None,
):
    return ChatParams(
        chat_template=chat_template,
        chat_template_content_format=chat_template_content_format,
        chat_template_kwargs=(
            chat_template_kwargs if chat_template_kwargs is not None else {}
        ),
        reasoning_effort=reasoning_effort,
        mm_processor_kwargs=mm_processor_kwargs,
    )


def _call_validate_chat_template(
    renderer, request_chat_template, chat_template_kwargs=None, *, template_config=None
):
    renderer.validate_chat_template(
        request_chat_template, chat_template_kwargs, template_config=template_config
    )


def _call_validate_request_mm_kwargs(
    renderer, *, mm_processor_kwargs=None, media_io_kwargs=None
):
    renderer.validate_request_mm_kwargs(
        mm_processor_kwargs=mm_processor_kwargs, media_io_kwargs=media_io_kwargs
    )


def _call_resolve(renderer, chat_params, **kwargs):
    return renderer.resolve_chat_params(chat_params, **kwargs)


# === ChatTemplateConfig ===================================================


class TestChatTemplateConfigDefaults:
    """Defaults must match the pre-refactor wiring exactly."""

    def test_default_chat_template_is_none(self):
        assert ChatTemplateConfig().chat_template is None

    def test_default_content_format_is_auto(self):
        assert ChatTemplateConfig().chat_template_content_format == "auto"

    def test_default_trust_flag_is_false(self):
        assert ChatTemplateConfig().trust_request_chat_template is False

    def test_default_kwargs_is_none(self):
        assert ChatTemplateConfig().default_chat_template_kwargs is None

    def test_default_tool_dicts_is_none(self):
        assert ChatTemplateConfig().tool_dicts is None

    def test_default_reasoning_effort_map_is_none(self):
        assert ChatTemplateConfig().reasoning_effort_map is None


class TestChatTemplateConfigToChatParams:
    """`to_chat_params` forwards exactly the three chat-only fields."""

    def test_explicit_values_forwarded(self):
        config = _make_config(
            chat_template="template.jinja",
            chat_template_content_format="string",
            default_chat_template_kwargs={"foo": "bar"},
        )
        params = config.to_chat_params()
        assert params.chat_template == "template.jinja"
        assert params.chat_template_content_format == "string"
        assert params.chat_template_kwargs == {"foo": "bar"}

    def test_none_kwargs_becomes_empty_dict(self):
        params = _make_config(default_chat_template_kwargs=None).to_chat_params()
        assert params.chat_template_kwargs == {}

    def test_none_template_forwarded_as_none(self):
        assert _make_config().to_chat_params().chat_template is None


# === MultiModalRequestPolicy ==============================================


class TestMultiModalRequestPolicy:
    """MM request policy defaults must fail closed."""

    def test_default_trust_is_false(self):
        assert MultiModalRequestPolicy().trust_request_mm_kwargs is False

    def test_explicit_true(self):
        policy = MultiModalRequestPolicy(trust_request_mm_kwargs=True)
        assert policy.trust_request_mm_kwargs is True


# === set_chat_template_config =============================================


class TestSetChatTemplateConfig:
    """`set_chat_template_config` installs or clears the config."""

    def test_install_replaces_attribute(self):
        renderer = _BaseStubRenderer()
        config = _make_config(chat_template="t")
        renderer.set_chat_template_config(config)
        assert renderer.chat_template_config is config

    def test_none_clears_attribute(self):
        renderer = _BaseStubRenderer(chat_template_config=_make_config())
        renderer.set_chat_template_config(None)
        assert renderer.chat_template_config is None

    def test_install_after_clear(self):
        renderer = _BaseStubRenderer()
        renderer.set_chat_template_config(None)
        config = _make_config()
        renderer.set_chat_template_config(config)
        assert renderer.chat_template_config is config


# === validate_chat_template ===============================================


class TestValidateChatTemplateNoRequest:
    """A request that supplies no template must never be rejected."""

    @pytest.mark.parametrize(
        "config",
        [
            None,
            _make_config(),
            _make_config(trust_request_chat_template=True),
        ],
    )
    def test_no_request_template_no_raise(self, config):
        renderer = _BaseStubRenderer(chat_template_config=config)
        _call_validate_chat_template(renderer, None, None)


class TestValidateChatTemplateUntrusted:
    """Without trust a request-supplied template must be rejected."""

    def test_config_none_raises(self):
        renderer = _BaseStubRenderer(chat_template_config=None)
        with pytest.raises(VLLMValidationError, match="trust-request-chat-template"):
            _call_validate_chat_template(renderer, "template.jinja", None)

    def test_trust_disabled_raises(self):
        config = _make_config(trust_request_chat_template=False)
        renderer = _BaseStubRenderer(chat_template_config=config)
        with pytest.raises(VLLMValidationError):
            _call_validate_chat_template(renderer, "template.jinja", None)


class TestValidateChatTemplateTrusted:
    """When trust is granted, request templates pass validation."""

    def test_trust_enabled_passes(self):
        config = _make_config(trust_request_chat_template=True)
        renderer = _BaseStubRenderer(chat_template_config=config)
        _call_validate_chat_template(renderer, "template.jinja", None)


class TestValidateChatTemplateOverrideConfig:
    """An explicit `template_config` argument wins over `self`."""

    def test_explicit_trusted_overrides_untrusted_default(self):
        renderer = _BaseStubRenderer(
            chat_template_config=_make_config(trust_request_chat_template=False)
        )
        explicit = _make_config(trust_request_chat_template=True)
        _call_validate_chat_template(
            renderer, "template.jinja", None, template_config=explicit
        )

    def test_explicit_untrusted_overrides_trusted_default(self):
        renderer = _BaseStubRenderer(
            chat_template_config=_make_config(trust_request_chat_template=True)
        )
        explicit = _make_config(trust_request_chat_template=False)
        with pytest.raises(VLLMValidationError):
            _call_validate_chat_template(
                renderer, "template.jinja", None, template_config=explicit
            )

    def test_explicit_none_falls_back_to_self(self):
        config = _make_config(trust_request_chat_template=True)
        renderer = _BaseStubRenderer(chat_template_config=config)
        _call_validate_chat_template(
            renderer, "template.jinja", None, template_config=None
        )


# === validate_request_mm_kwargs ===========================================


class TestValidateRequestMMKwargsTrusted:
    """When trusted, all per-request overrides are accepted verbatim."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(mm_processor_kwargs={"foo": 1}, media_io_kwargs=None),
            dict(mm_processor_kwargs=None, media_io_kwargs={"image": {"x": 1}}),
            dict(mm_processor_kwargs={"a": 1}, media_io_kwargs={"image": {"b": 2}}),
        ],
    )
    def test_trusted_kwargs_no_raise(self, kwargs):
        policy = MultiModalRequestPolicy(trust_request_mm_kwargs=True)
        renderer = _BaseStubRenderer(mm_request_policy=policy)
        _call_validate_request_mm_kwargs(renderer, **kwargs)


class TestValidateRequestMMKwargsUntrusted:
    """Without trust, either override must be rejected."""

    def test_mm_processor_kwargs_raises(self):
        renderer = _BaseStubRenderer()
        with pytest.raises(VLLMValidationError, match="mm_processor_kwargs"):
            _call_validate_request_mm_kwargs(renderer, mm_processor_kwargs={"x": 1})

    def test_media_io_kwargs_raises(self):
        renderer = _BaseStubRenderer()
        with pytest.raises(VLLMValidationError, match="media_io_kwargs"):
            _call_validate_request_mm_kwargs(
                renderer, media_io_kwargs={"image": {"x": 1}}
            )

    def test_mm_processor_kwargs_checked_first(self):
        renderer = _BaseStubRenderer()
        with pytest.raises(VLLMValidationError, match="mm_processor_kwargs"):
            _call_validate_request_mm_kwargs(
                renderer,
                mm_processor_kwargs={"a": 1},
                media_io_kwargs={"image": {"b": 2}},
            )


class TestValidateRequestMMKwargsEmpty:
    """None / empty overrides are accepted regardless of trust."""

    @pytest.mark.parametrize(
        "policy",
        [None, MultiModalRequestPolicy(trust_request_mm_kwargs=False)],
    )
    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(mm_processor_kwargs=None, media_io_kwargs=None),
            dict(mm_processor_kwargs={}, media_io_kwargs={}),
        ],
    )
    def test_empty_kwargs_no_raise(self, policy, kwargs):
        renderer = _BaseStubRenderer(mm_request_policy=policy)
        _call_validate_request_mm_kwargs(renderer, **kwargs)


# === validate_request_chat_template_kwargs ================================


class TestValidateRequestChatTemplateKwargsBase:
    """The base class reserves nothing; every kwarg is accepted."""

    def test_none_kwargs_no_raise(self):
        _BaseStubRenderer.validate_request_chat_template_kwargs(None)

    @pytest.mark.parametrize(
        "kwarg", ["tokenize", "padding", "max_length", "tokenizer_kwargs"]
    )
    def test_known_server_owned_names_pass_in_base(self, kwarg):
        _BaseStubRenderer.validate_request_chat_template_kwargs({kwarg: True})


class TestValidateRequestChatTemplateKwargsServerOwned:
    """A renderer that declares server-owned keys must reject them."""

    @pytest.mark.parametrize(
        "kwarg", ["tokenize", "padding", "max_length", "tokenizer_kwargs"]
    )
    def test_each_server_owned_kwarg_raises(self, kwarg):
        with pytest.raises(VLLMValidationError, match=kwarg):
            _ServerOwnedStubRenderer.validate_request_chat_template_kwargs(
                {kwarg: True}
            )

    def test_multiple_reserved_kwargs_raise(self):
        with pytest.raises(VLLMValidationError):
            _ServerOwnedStubRenderer.validate_request_chat_template_kwargs(
                {"tokenize": True, "padding": True}
            )

    @pytest.mark.parametrize("kwargs", [{}, {"foo": 1}, {"reasoning_effort": "high"}])
    def test_non_reserved_kwargs_pass(self, kwargs):
        _ServerOwnedStubRenderer.validate_request_chat_template_kwargs(kwargs)

    def test_none_kwargs_pass(self):
        _ServerOwnedStubRenderer.validate_request_chat_template_kwargs(None)


# === validate_request_chat_template =======================================


class TestValidateRequestChatTemplateBase:
    """Base implementation accepts everything (subclasses may tighten)."""

    def test_base_is_noop(self):
        _BaseStubRenderer().validate_request_chat_template()

    def test_subclass_is_noop(self):
        _ServerOwnedStubRenderer().validate_request_chat_template()


# === resolve_chat_params: template ========================================


class TestResolveChatParamsTemplate:
    """Request template beats config template; config fills `None`."""

    def test_request_template_overrides_config(self):
        renderer = _BaseStubRenderer(_make_config(chat_template="server"))
        resolved = _call_resolve(renderer, _make_chat_params(chat_template="request"))
        assert resolved.chat_template == "request"

    def test_config_template_fills_none(self):
        renderer = _BaseStubRenderer(_make_config(chat_template="server"))
        resolved = _call_resolve(renderer, _make_chat_params(chat_template=None))
        assert resolved.chat_template == "server"

    def test_no_config_keeps_none(self):
        renderer = _BaseStubRenderer(chat_template_config=None)
        resolved = _call_resolve(renderer, _make_chat_params(chat_template=None))
        assert resolved.chat_template is None


# === resolve_chat_params: content format ==================================


class TestResolveChatParamsContentFormat:
    """`"auto"` is filled from config; explicit values are preserved."""

    def test_auto_replaced_by_config(self):
        renderer = _BaseStubRenderer(
            _make_config(chat_template_content_format="string")
        )
        resolved = _call_resolve(
            renderer, _make_chat_params(chat_template_content_format="auto")
        )
        assert resolved.chat_template_content_format == "string"

    @pytest.mark.parametrize("explicit", ["string", "openai"])
    def test_explicit_format_preserved(self, explicit):
        renderer = _BaseStubRenderer(
            _make_config(chat_template_content_format="string")
        )
        resolved = _call_resolve(
            renderer,
            _make_chat_params(chat_template_content_format=explicit),
        )
        assert resolved.chat_template_content_format == explicit

    def test_auto_without_config_stays_auto(self):
        renderer = _BaseStubRenderer(chat_template_config=None)
        resolved = _call_resolve(
            renderer, _make_chat_params(chat_template_content_format="auto")
        )
        assert resolved.chat_template_content_format == "auto"


# === resolve_chat_params: reasoning effort ================================


class TestResolveChatParamsReasoningEffort:
    """Reasoning effort is injected exactly once and cleared afterwards."""

    def test_no_reasoning_effort_no_injection(self):
        renderer = _BaseStubRenderer(_make_config())
        resolved = _call_resolve(renderer, _make_chat_params(reasoning_effort=None))
        assert "reasoning_effort" not in resolved.chat_template_kwargs
        assert "enable_thinking" not in resolved.chat_template_kwargs
        assert resolved.reasoning_effort is None

    def test_reasoning_effort_injected_and_cleared(self):
        renderer = _BaseStubRenderer(_make_config())
        resolved = _call_resolve(renderer, _make_chat_params(reasoning_effort="high"))
        assert resolved.chat_template_kwargs["reasoning_effort"] == "high"
        assert resolved.chat_template_kwargs["enable_thinking"] is True
        # Top-level field must be cleared once it has been folded into kwargs.
        assert resolved.reasoning_effort is None

    def test_reasoning_effort_none_sets_enable_thinking_false(self):
        renderer = _BaseStubRenderer(_make_config())
        resolved = _call_resolve(renderer, _make_chat_params(reasoning_effort="none"))
        assert resolved.chat_template_kwargs["reasoning_effort"] == "none"
        assert resolved.chat_template_kwargs["enable_thinking"] is False

    def test_reasoning_effort_map_applied(self):
        renderer = _BaseStubRenderer(
            _make_config(reasoning_effort_map={"high": "medium"})
        )
        resolved = _call_resolve(renderer, _make_chat_params(reasoning_effort="high"))
        assert resolved.chat_template_kwargs["reasoning_effort"] == "medium"

    def test_existing_enable_thinking_preserved(self):
        # `setdefault` must not clobber an explicit user value.
        renderer = _BaseStubRenderer(_make_config())
        resolved = _call_resolve(
            renderer,
            _make_chat_params(
                reasoning_effort="high",
                chat_template_kwargs={"enable_thinking": False},
            ),
        )
        assert resolved.chat_template_kwargs["enable_thinking"] is False


# === resolve_chat_params: template kwargs priority ========================


class TestResolveChatParamsTemplateKwargs:
    """`template_kwargs` merges over config defaults but not over the request."""

    def test_template_kwargs_merged_into_defaults(self):
        renderer = _BaseStubRenderer(
            _make_config(default_chat_template_kwargs={"foo": "server"})
        )
        resolved = _call_resolve(
            renderer, _make_chat_params(), template_kwargs={"bar": "resolver"}
        )
        assert resolved.chat_template_kwargs["foo"] == "server"
        assert resolved.chat_template_kwargs["bar"] == "resolver"

    def test_template_kwargs_override_config_defaults(self):
        renderer = _BaseStubRenderer(
            _make_config(default_chat_template_kwargs={"foo": "server"})
        )
        resolved = _call_resolve(
            renderer, _make_chat_params(), template_kwargs={"foo": "resolver"}
        )
        assert resolved.chat_template_kwargs["foo"] == "resolver"

    def test_request_kwargs_override_template_kwargs(self):
        renderer = _BaseStubRenderer(_make_config())
        resolved = _call_resolve(
            renderer,
            _make_chat_params(chat_template_kwargs={"foo": "request"}),
            template_kwargs={"foo": "resolver"},
        )
        assert resolved.chat_template_kwargs["foo"] == "request"


# === resolve_chat_params: mm_processor_kwargs =============================


class TestResolveChatParamsMMProcessorKwargs:
    """`mm_processor_kwargs` is forwarded to `with_defaults`."""

    def test_mm_processor_kwargs_forwarded_when_unset(self):
        renderer = _BaseStubRenderer(_make_config())
        resolved = _call_resolve(
            renderer, _make_chat_params(), mm_processor_kwargs={"foo": 1}
        )
        assert resolved.mm_processor_kwargs == {"foo": 1}

    def test_mm_processor_kwargs_default_does_not_clobber_explicit(self):
        renderer = _BaseStubRenderer(_make_config())
        resolved = _call_resolve(
            renderer,
            _make_chat_params(mm_processor_kwargs={"bar": 2}),
            mm_processor_kwargs={"foo": 1},
        )
        # Whichever resolution policy holds, the explicit value must not
        # be silently replaced by `None`.
        assert resolved.mm_processor_kwargs is not None
        assert resolved.mm_processor_kwargs.get("bar") == 2
