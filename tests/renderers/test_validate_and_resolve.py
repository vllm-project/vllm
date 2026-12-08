# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, TokenizersBackend

from vllm.config import ModelConfig, VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.renderers.base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from vllm.renderers.chat_utils import ChatCompletionMessageParam
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import ChatParams
from vllm.renderers.types import ChatTemplateConfig, MultiModalRequestPolicy
from vllm.transformers_utils.chat_templates.registry import CHAT_TEMPLATES_DIR

# ============================================================================
# Renderer construction
# ============================================================================


@pytest.fixture
def make_renderer(tmp_path: Path) -> Iterator[Callable[..., HfRenderer]]:
    """Factory for an `HfRenderer` on a synthetic GPT2 config."""
    GPT2Config(architectures=["GPT2LMHeadModel"]).save_pretrained(tmp_path)
    created: list[HfRenderer] = []

    def _factory(
        *,
        chat_template_config: ChatTemplateConfig | None = None,
        mm_request_policy: MultiModalRequestPolicy | None = None,
        tokenizer: TokenizersBackend | None = None,
    ) -> HfRenderer:
        model_config = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True)
        renderer = HfRenderer(
            VllmConfig(model_config=model_config), tokenizer=tokenizer
        )
        if chat_template_config is not None:
            renderer.set_chat_template_config(chat_template_config)
        if mm_request_policy is not None:
            renderer.set_mm_request_policy(mm_request_policy)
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
    renderer: HfRenderer,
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
    renderer: HfRenderer,
    *,
    mm_processor_kwargs: dict | None = None,
    media_io_kwargs: dict | None = None,
) -> None:
    renderer.validate_request_mm_kwargs(
        mm_processor_kwargs=mm_processor_kwargs,
        media_io_kwargs=media_io_kwargs,
    )


def _call_resolve(
    renderer: HfRenderer, chat_params: ChatParams, **kwargs
) -> ChatParams:
    return renderer.resolve_chat_params(chat_params, **kwargs)


# ============================================================================
# ChatTemplateConfig.to_chat_params
# ============================================================================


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
# Offline template resolution
# ============================================================================


class TestOfflineTemplateResolution:
    """Offline resolution loads sources and preserves literal template text."""

    def test_string_path_loads_file_contents(self, tmp_path: Path) -> None:
        template = "{{ messages }}"
        path = tmp_path / "template.jinja"
        path.write_text(template, encoding="utf-8")

        config = _make_config(chat_template=str(path))
        assert config.resolve_offline_template() == template

    def test_inline_jinja_is_preserved(self) -> None:
        template = "{{ messages }}"
        config = _make_config(chat_template=template)
        assert config.resolve_offline_template() == template

    def test_builtin_name_resolves_without_changing_config(self) -> None:
        name = "template_chatml.jinja"
        config = _make_config(chat_template=name)
        expected = (CHAT_TEMPLATES_DIR / name).read_text(encoding="utf-8")

        assert config.resolve_offline_template() == expected
        assert config.to_chat_params().chat_template == name

    @pytest.mark.parametrize("copy_config", [False, True], ids=["original", "copied"])
    @pytest.mark.parametrize("as_string", [False, True], ids=["path", "string"])
    def test_file_contents_matching_template_names_stay_literal(
        self, tmp_path: Path, make_renderer, copy_config: bool, as_string: bool
    ) -> None:
        name = "template_chatml.jinja"
        path = tmp_path / "template.jinja"
        path.write_text(name, encoding="utf-8")

        config = _make_config(chat_template=str(path) if as_string else path)
        if copy_config:
            config = replace(config, default_chat_template_kwargs={"test": True})
        named_template = (
            "{% for message in messages %}{% for part in message.content %}"
            "{{ part.text }}{% endfor %}{% endfor %}"
        )
        tokenizer = TokenizersBackend(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
            unk_token="[UNK]",
            chat_template={name: named_template},
        )
        renderer = make_renderer(tokenizer=tokenizer)
        messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "hi"}]
        for template, expected in (
            (config.resolve_offline_template(), name),
            (name, "hi"),
        ):
            _, prompt = renderer.render_messages(
                messages,
                ChatParams(
                    chat_template=template, chat_template_kwargs={"tokenize": False}
                ),
            )
            assert prompt.get("prompt") == expected

    def test_missing_string_path_raises_validation_error(self, tmp_path: Path) -> None:
        config = _make_config(chat_template=str(tmp_path / "missing.jinja"))
        with pytest.raises(VLLMValidationError, match="looks like a file path"):
            config.resolve_offline_template()


# ============================================================================
# validate_chat_template
# ============================================================================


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
    """`None` / empty payloads are not overrides and skip the trust gate."""

    def test_empty_payload_accepted_without_trust(self, make_renderer) -> None:
        renderer = make_renderer()
        _call_validate_request_mm_kwargs(
            renderer, mm_processor_kwargs=None, media_io_kwargs=None
        )
        _call_validate_request_mm_kwargs(
            renderer, mm_processor_kwargs={}, media_io_kwargs={}
        )
        with pytest.raises(VLLMValidationError):
            _call_validate_request_mm_kwargs(renderer, mm_processor_kwargs={"x": 1})


# ============================================================================
# validate_request_chat_template_kwargs
# ============================================================================


class TestValidateRequestChatTemplateKwargsServerOwned:
    """`HfRenderer` reserves the tokenizer-owned HF names."""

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
        # Guards against over-blocking: only the reserved set is rejected.
        HfRenderer.validate_request_chat_template_kwargs(kwargs)


# ============================================================================
# resolve_chat_params
# ============================================================================


class TestResolveChatParamsReasoningEffortCleanup:
    """`reasoning_effort` is folded into kwargs and cleared afterwards."""

    def test_top_level_field_cleared(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = _call_resolve(renderer, _make_chat_params(reasoning_effort="high"))
        assert resolved.reasoning_effort is None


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


class TestResolveChatParamsTemplateKwargs:
    """Priority: `request.chat_template_kwargs > template_kwargs > config`."""

    def test_generation_defaults_apply_without_task_config(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = _call_resolve(renderer, _make_chat_params())
        assert resolved.chat_template_kwargs == {
            "add_generation_prompt": True,
            "continue_final_message": False,
        }

        task_params = _call_resolve(
            renderer, _make_chat_params(), template_config=ChatTemplateConfig()
        )
        assert task_params.chat_template_kwargs == {}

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
    """`mm_processor_kwargs` is forwarded to `ChatParams.with_defaults`."""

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


# ============================================================================
# resolve_responses_chat_params
# ============================================================================


class TestResolveResponsesChatParamsTemplateKwargs:
    """Explicit null and auto pass through without server defaults."""

    @pytest.mark.parametrize("value", [None, "auto"])
    def test_explicit_value_preserved_without_defaults(
        self, make_renderer, value: str | None
    ) -> None:
        renderer = make_renderer()
        resolved = renderer.resolve_responses_chat_params(
            _make_chat_params(
                chat_template_kwargs={"mode": value, "enable_thinking": value}
            )
        )

        assert resolved.chat_template_kwargs == {
            "mode": value,
            "enable_thinking": value,
            "add_generation_prompt": True,
            "continue_final_message": False,
        }

    def test_explicit_values_defer_to_server_defaults(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(
                default_chat_template_kwargs={"mode": "strict", "enable_thinking": True}
            )
        )
        resolved = renderer.resolve_responses_chat_params(
            _make_chat_params(
                chat_template_kwargs={"mode": "auto", "enable_thinking": None}
            )
        )

        assert resolved.chat_template_kwargs == {
            "mode": "strict",
            "enable_thinking": True,
            "add_generation_prompt": True,
            "continue_final_message": False,
        }

    def test_resolved_values_take_precedence(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = renderer.resolve_responses_chat_params(
            _make_chat_params(
                reasoning_effort="high",
                chat_template_kwargs={"reasoning_effort": "auto", "mode": None},
            ),
            template_kwargs={"mode": "strict"},
        )

        assert resolved.chat_template_kwargs == {
            "reasoning_effort": "high",
            "enable_thinking": True,
            "mode": "strict",
            "add_generation_prompt": True,
            "continue_final_message": False,
        }
