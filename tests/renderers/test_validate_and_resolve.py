# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Iterator

import pytest

from vllm.config import ModelConfig, VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.renderers.base import (
    HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS,
    BaseRenderer,
)
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import ChatParams
from vllm.renderers.types import ChatTemplateConfig, MultiModalRequestPolicy
from vllm.tokenizers import cached_tokenizer_from_config

# ============================================================================
# Renderer construction
# ============================================================================


def _make_renderer() -> HfRenderer:
    """Build a real `HfRenderer` backed by a real tokenizer."""
    model_config = ModelConfig(
        model="llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
        max_model_len=4096,
        mm_processor_cache_gb=4.0,
    )
    return HfRenderer(
        VllmConfig(model_config=model_config),
        cached_tokenizer_from_config(model_config),
    )


@pytest.fixture
def make_renderer() -> Iterator[Callable[..., HfRenderer]]:
    """Factory that builds a real `HfRenderer` and shuts it down afterwards."""
    created: list[HfRenderer] = []

    def _factory(
        *,
        chat_template_config: ChatTemplateConfig | None = None,
        mm_request_policy: MultiModalRequestPolicy | None = None,
    ) -> HfRenderer:
        renderer = _make_renderer()
        if chat_template_config is not None:
            renderer.set_chat_template_config(chat_template_config)
        if mm_request_policy is not None:
            renderer.mm_request_policy = mm_request_policy
        created.append(renderer)
        return renderer

    yield _factory
    for renderer in created:
        renderer.shutdown()


# ============================================================================
# Small helpers
# ============================================================================


def _make_config(**overrides) -> ChatTemplateConfig:
    return ChatTemplateConfig(**overrides)


def _make_chat_params(
    *,
    chat_template: str | None = None,
    chat_template_content_format: str = "auto",
    chat_template_kwargs: dict | None = None,
    reasoning_effort: str | None = None,
    mm_processor_kwargs: dict | None = None,
) -> ChatParams:
    return ChatParams(
        chat_template=chat_template,
        chat_template_content_format=chat_template_content_format,  # type: ignore[arg-type]
        chat_template_kwargs=(
            chat_template_kwargs if chat_template_kwargs is not None else {}
        ),
        reasoning_effort=reasoning_effort,
        mm_processor_kwargs=mm_processor_kwargs,
    )


def _call_validate_chat_template(
    renderer: BaseRenderer,
    request_chat_template: str | None,
    chat_template_kwargs: dict | None = None,
    *,
    template_config: ChatTemplateConfig | None = None,
) -> None:
    renderer.validate_chat_template(
        request_chat_template,
        chat_template_kwargs,
        template_config=template_config,
    )


def _call_validate_request_mm_kwargs(
    renderer: BaseRenderer,
    *,
    mm_processor_kwargs: dict | None = None,
    media_io_kwargs: dict | None = None,
) -> None:
    renderer.validate_request_mm_kwargs(
        mm_processor_kwargs=mm_processor_kwargs,
        media_io_kwargs=media_io_kwargs,
    )


def _call_resolve(
    renderer: BaseRenderer, chat_params: ChatParams, **kwargs
) -> ChatParams:
    return renderer.resolve_chat_params(chat_params, **kwargs)


# ============================================================================
# ChatTemplateConfig
# ============================================================================


class TestChatTemplateConfigDefaults:
    """Defaults must match the pre-refactor wiring exactly (fail closed)."""

    def test_default_chat_template_is_none(self) -> None:
        assert ChatTemplateConfig().chat_template is None

    def test_default_content_format_is_auto(self) -> None:
        assert ChatTemplateConfig().chat_template_content_format == "auto"

    def test_default_trust_flag_is_false(self) -> None:
        assert ChatTemplateConfig().trust_request_chat_template is False

    def test_default_kwargs_is_none(self) -> None:
        assert ChatTemplateConfig().default_chat_template_kwargs is None

    def test_default_tool_dicts_is_none(self) -> None:
        assert ChatTemplateConfig().tool_dicts is None

    def test_default_reasoning_effort_map_is_none(self) -> None:
        assert ChatTemplateConfig().reasoning_effort_map is None


class TestChatTemplateConfigToChatParams:
    """`to_chat_params` forwards exactly the three chat-only fields."""

    def test_explicit_values_forwarded(self) -> None:
        config = _make_config(
            chat_template="template.jinja",
            chat_template_content_format="string",
            default_chat_template_kwargs={"foo": "bar"},
        )
        params = config.to_chat_params()
        assert params.chat_template == "template.jinja"
        assert params.chat_template_content_format == "string"
        assert params.chat_template_kwargs == {"foo": "bar"}

    def test_none_kwargs_becomes_empty_dict(self) -> None:
        params = _make_config(default_chat_template_kwargs=None).to_chat_params()
        assert params.chat_template_kwargs == {}

    def test_none_template_forwarded_as_none(self) -> None:
        assert _make_config().to_chat_params().chat_template is None


# ============================================================================
# MultiModalRequestPolicy
# ============================================================================


class TestMultiModalRequestPolicy:
    """MM request policy defaults must fail closed."""

    def test_default_trust_is_false(self) -> None:
        assert MultiModalRequestPolicy().trust_request_mm_kwargs is False

    def test_explicit_true(self) -> None:
        policy = MultiModalRequestPolicy(trust_request_mm_kwargs=True)
        assert policy.trust_request_mm_kwargs is True


# ============================================================================
# set_chat_template_config
# ============================================================================


class TestSetChatTemplateConfig:
    """`set_chat_template_config` installs or clears the config."""

    def test_install_replaces_attribute(self, make_renderer) -> None:
        renderer = make_renderer()
        config = _make_config(chat_template="t")
        renderer.set_chat_template_config(config)
        assert renderer.chat_template_config is config

    def test_none_clears_attribute(self, make_renderer) -> None:
        renderer = make_renderer(chat_template_config=_make_config())
        renderer.set_chat_template_config(None)
        assert renderer.chat_template_config is None

    def test_install_after_clear(self, make_renderer) -> None:
        renderer = make_renderer()
        renderer.set_chat_template_config(None)
        config = _make_config()
        renderer.set_chat_template_config(config)
        assert renderer.chat_template_config is config


# ============================================================================
# validate_chat_template
# ============================================================================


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
    def test_no_request_template_no_raise(self, make_renderer, config) -> None:
        renderer = make_renderer(chat_template_config=config)
        _call_validate_chat_template(renderer, None, None)


class TestValidateChatTemplateUntrusted:
    """Without trust, a request-supplied template must be rejected.

    The default `ChatTemplateConfig` (and `None`) must fail closed, and
    the rejection must carry `--trust-request-chat-template` in its
    message so operators know how to fix it.
    """

    def test_config_none_raises(self, make_renderer) -> None:
        # Real `__init__` leaves `chat_template_config = None`; a request
        # template must not slip through in that state.
        renderer = make_renderer()
        with pytest.raises(VLLMValidationError, match="trust-request-chat-template"):
            _call_validate_chat_template(renderer, "template.jinja", None)

    def test_trust_disabled_raises(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(trust_request_chat_template=False)
        )
        with pytest.raises(VLLMValidationError):
            _call_validate_chat_template(renderer, "template.jinja", None)


class TestValidateChatTemplateTrusted:
    """When trust is granted, request templates pass validation."""

    def test_trust_enabled_passes(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(trust_request_chat_template=True)
        )
        _call_validate_chat_template(renderer, "template.jinja", None)


class TestValidateChatTemplateOverrideConfig:
    """An explicit `template_config` wins over `self.chat_template_config`."""

    def test_explicit_trusted_overrides_untrusted_default(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(trust_request_chat_template=False)
        )
        _call_validate_chat_template(
            renderer,
            "template.jinja",
            None,
            template_config=_make_config(trust_request_chat_template=True),
        )

    def test_explicit_untrusted_overrides_trusted_default(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(trust_request_chat_template=True)
        )
        with pytest.raises(VLLMValidationError):
            _call_validate_chat_template(
                renderer,
                "template.jinja",
                None,
                template_config=_make_config(trust_request_chat_template=False),
            )

    def test_explicit_none_falls_back_to_self(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(trust_request_chat_template=True)
        )
        _call_validate_chat_template(
            renderer, "template.jinja", None, template_config=None
        )


# ============================================================================
# validate_request_mm_kwargs
# ============================================================================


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
    def test_trusted_kwargs_no_raise(self, make_renderer, kwargs) -> None:
        renderer = make_renderer(
            mm_request_policy=MultiModalRequestPolicy(trust_request_mm_kwargs=True)
        )
        _call_validate_request_mm_kwargs(renderer, **kwargs)


class TestValidateRequestMMKwargsUntrusted:
    """Without trust, either override must be rejected (fail closed)."""

    def test_mm_processor_kwargs_raises(self, make_renderer) -> None:
        renderer = make_renderer()
        with pytest.raises(VLLMValidationError, match="mm_processor_kwargs"):
            _call_validate_request_mm_kwargs(renderer, mm_processor_kwargs={"x": 1})

    def test_media_io_kwargs_raises(self, make_renderer) -> None:
        renderer = make_renderer()
        with pytest.raises(VLLMValidationError, match="media_io_kwargs"):
            _call_validate_request_mm_kwargs(
                renderer, media_io_kwargs={"image": {"x": 1}}
            )

    def test_mm_processor_kwargs_checked_first(self, make_renderer) -> None:
        renderer = make_renderer()
        with pytest.raises(VLLMValidationError, match="mm_processor_kwargs"):
            _call_validate_request_mm_kwargs(
                renderer,
                mm_processor_kwargs={"a": 1},
                media_io_kwargs={"image": {"b": 2}},
            )


class TestValidateRequestMMKwargsEmpty:
    """None / empty overrides are accepted regardless of trust.

    `policy=None` means "use the `__init__` default", which must also
    accept empty payloads.
    """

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
    def test_empty_kwargs_no_raise(self, make_renderer, policy, kwargs) -> None:
        renderer = make_renderer(mm_request_policy=policy)
        _call_validate_request_mm_kwargs(renderer, **kwargs)


# ============================================================================
# validate_request_chat_template_kwargs
# ============================================================================


class TestValidateRequestChatTemplateKwargsBase:
    """The base `BaseRenderer` reserves nothing; every kwarg is accepted."""

    def test_base_owns_no_kwargs(self) -> None:
        assert BaseRenderer._server_owned_chat_template_kwargs == frozenset()

    def test_none_kwargs_no_raise(self) -> None:
        BaseRenderer.validate_request_chat_template_kwargs(None)

    @pytest.mark.parametrize(
        "kwarg", ["tokenize", "padding", "max_length", "tokenizer_kwargs"]
    )
    def test_known_server_owned_names_pass_in_base(self, kwarg: str) -> None:
        BaseRenderer.validate_request_chat_template_kwargs({kwarg: True})


class TestValidateRequestChatTemplateKwargsServerOwned:
    """`HfRenderer` reserves the tokenizer-owned HF names.

    Both `SERVER_OWNED_CHAT_TEMPLATE_KWARGS` and the HF-only extras
    (`return_dict` / `return_tensors`) must be rejected, and the
    offending key must be named in the error message.
    """

    @pytest.mark.parametrize("kwarg", sorted(HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS))
    def test_each_server_owned_kwarg_raises(self, kwarg: str) -> None:
        with pytest.raises(VLLMValidationError, match=kwarg):
            HfRenderer.validate_request_chat_template_kwargs({kwarg: True})

    def test_multiple_reserved_kwargs_raise(self) -> None:
        with pytest.raises(VLLMValidationError):
            HfRenderer.validate_request_chat_template_kwargs(
                {"tokenize": True, "padding": True}
            )

    @pytest.mark.parametrize("kwargs", [{}, {"foo": 1}, {"reasoning_effort": "high"}])
    def test_non_reserved_kwargs_pass(self, kwargs) -> None:
        HfRenderer.validate_request_chat_template_kwargs(kwargs)

    def test_none_kwargs_pass(self) -> None:
        HfRenderer.validate_request_chat_template_kwargs(None)


# ============================================================================
# validate_request_chat_template
# ============================================================================


class TestValidateRequestChatTemplate:
    """`HfRenderer` inherits the base no-op and accepts the request."""

    def test_hf_renderer_is_noop(self, make_renderer) -> None:
        renderer = make_renderer()
        # Must not raise: `HfRenderer` does not override
        # `validate_request_chat_template`.
        renderer.validate_request_chat_template()


# ============================================================================
# resolve_chat_params
# ============================================================================


class TestResolveChatParamsTemplate:
    """Request template beats config template; config fills `None`."""

    def test_request_template_overrides_config(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(chat_template="server")
        )
        resolved = _call_resolve(renderer, _make_chat_params(chat_template="request"))
        assert resolved.chat_template == "request"

    def test_config_template_fills_none(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(chat_template="server")
        )
        resolved = _call_resolve(renderer, _make_chat_params(chat_template=None))
        assert resolved.chat_template == "server"

    def test_no_config_keeps_none(self, make_renderer) -> None:
        # `BaseRenderer.__init__` leaves `chat_template_config = None`.
        renderer = make_renderer()
        resolved = _call_resolve(renderer, _make_chat_params(chat_template=None))
        assert resolved.chat_template is None


class TestResolveChatParamsContentFormat:
    """`"auto"` is filled from config; explicit values are preserved."""

    def test_auto_replaced_by_config(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(chat_template_content_format="string")
        )
        resolved = _call_resolve(
            renderer, _make_chat_params(chat_template_content_format="auto")
        )
        assert resolved.chat_template_content_format == "string"

    @pytest.mark.parametrize("explicit", ["string", "openai"])
    def test_explicit_format_preserved(self, make_renderer, explicit: str) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(chat_template_content_format="string")
        )
        resolved = _call_resolve(
            renderer, _make_chat_params(chat_template_content_format=explicit)
        )
        assert resolved.chat_template_content_format == explicit

    def test_auto_without_config_stays_auto(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = _call_resolve(
            renderer, _make_chat_params(chat_template_content_format="auto")
        )
        assert resolved.chat_template_content_format == "auto"


class TestResolveChatParamsReasoningEffort:
    """Reasoning effort is injected exactly once and cleared afterwards.

    Priority: `reasoning_effort_map` (if any) is applied first, then the
    mapped value is folded into `chat_template_kwargs` together with a
    derived `enable_thinking` flag; `setdefault` keeps any user-supplied
    value.
    """

    def test_no_reasoning_effort_no_injection(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = _call_resolve(renderer, _make_chat_params(reasoning_effort=None))
        assert "reasoning_effort" not in resolved.chat_template_kwargs
        assert "enable_thinking" not in resolved.chat_template_kwargs
        assert resolved.reasoning_effort is None

    def test_reasoning_effort_injected_and_cleared(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = _call_resolve(renderer, _make_chat_params(reasoning_effort="high"))
        assert resolved.chat_template_kwargs["reasoning_effort"] == "high"
        assert resolved.chat_template_kwargs["enable_thinking"] is True
        # The top-level field must be cleared once folded into kwargs.
        assert resolved.reasoning_effort is None

    def test_reasoning_effort_none_sets_enable_thinking_false(
        self, make_renderer
    ) -> None:
        renderer = make_renderer()
        resolved = _call_resolve(renderer, _make_chat_params(reasoning_effort="none"))
        assert resolved.chat_template_kwargs["reasoning_effort"] == "none"
        assert resolved.chat_template_kwargs["enable_thinking"] is False

    def test_reasoning_effort_map_applied(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(reasoning_effort_map={"high": "medium"})
        )
        resolved = _call_resolve(renderer, _make_chat_params(reasoning_effort="high"))
        assert resolved.chat_template_kwargs["reasoning_effort"] == "medium"

    def test_existing_enable_thinking_preserved(self, make_renderer) -> None:
        # `setdefault` must not clobber an explicit user value.
        renderer = make_renderer()
        resolved = _call_resolve(
            renderer,
            _make_chat_params(
                reasoning_effort="high",
                chat_template_kwargs={"enable_thinking": False},
            ),
        )
        assert resolved.chat_template_kwargs["enable_thinking"] is False


class TestResolveChatParamsTemplateKwargs:
    """Priority: `request.chat_template_kwargs > template_kwargs > config`."""

    def test_template_kwargs_merged_into_defaults(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(
                default_chat_template_kwargs={"foo": "server"}
            )
        )
        resolved = _call_resolve(
            renderer, _make_chat_params(), template_kwargs={"bar": "resolver"}
        )
        assert resolved.chat_template_kwargs["foo"] == "server"
        assert resolved.chat_template_kwargs["bar"] == "resolver"

    def test_template_kwargs_override_config_defaults(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(
                default_chat_template_kwargs={"foo": "server"}
            )
        )
        resolved = _call_resolve(
            renderer, _make_chat_params(), template_kwargs={"foo": "resolver"}
        )
        assert resolved.chat_template_kwargs["foo"] == "resolver"

    def test_request_kwargs_override_template_kwargs(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = _call_resolve(
            renderer,
            _make_chat_params(chat_template_kwargs={"foo": "request"}),
            template_kwargs={"foo": "resolver"},
        )
        assert resolved.chat_template_kwargs["foo"] == "request"


class TestResolveChatParamsMMProcessorKwargs:
    """`mm_processor_kwargs` is forwarded to `ChatParams.with_defaults`.

    The per-request value (already on `ChatParams`) must survive; the
    resolver-level default must not clobber it with `None`.
    """

    def test_mm_processor_kwargs_forwarded_when_unset(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = _call_resolve(
            renderer, _make_chat_params(), mm_processor_kwargs={"foo": 1}
        )
        assert resolved.mm_processor_kwargs == {"foo": 1}

    def test_mm_processor_kwargs_explicit_not_clobbered(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = _call_resolve(
            renderer,
            _make_chat_params(mm_processor_kwargs={"bar": 2}),
            mm_processor_kwargs={"foo": 1},
        )
        assert resolved.mm_processor_kwargs is not None
        assert resolved.mm_processor_kwargs.get("bar") == 2
