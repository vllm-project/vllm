# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
from transformers import GPT2Config

from tests.config_utils import create_test_vllm_config
from vllm.config import ModelConfig, VllmConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.renderers.base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from vllm.renderers.deepseek_v4 import DeepseekV4Renderer, DeepseekV41Renderer
from vllm.renderers.ergo import ErgoRenderer
from vllm.renderers.hf import HfRenderer
from vllm.renderers.mistral import MistralRenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.params import ChatParams, RawChatParams
from vllm.renderers.types import ChatTemplateConfig, MultiModalRequestPolicy

_DEFAULT_FLAGS = {"add_generation_prompt": True, "continue_final_message": False}

# ============================================================================
# Renderer construction
# ============================================================================


@pytest.fixture
def make_renderer(tmp_path: Path) -> Iterator[Callable[..., HfRenderer]]:
    """Factory for a tokenizer-less `HfRenderer` on a synthetic GPT2 config."""
    GPT2Config(architectures=["GPT2LMHeadModel"]).save_pretrained(tmp_path)
    created: list[HfRenderer] = []

    def _factory(
        *,
        chat_template_config: ChatTemplateConfig | None = None,
        mm_request_policy: MultiModalRequestPolicy | None = None,
    ) -> HfRenderer:
        model_config = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True)
        renderer = HfRenderer(VllmConfig(model_config=model_config), tokenizer=None)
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
    media_io_kwargs: dict | None = None,
    mm_processor_kwargs: dict | None = None,
) -> RawChatParams:
    return RawChatParams(
        chat_template=chat_template,
        chat_template_content_format=chat_template_content_format,  # type: ignore[arg-type]
        chat_template_kwargs=chat_template_kwargs,
        reasoning_effort=reasoning_effort,
        media_io_kwargs=media_io_kwargs,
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
    renderer: HfRenderer, chat_params: RawChatParams, **kwargs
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
# ChatTemplateConfig validation and offline resolution
# ============================================================================


class TestChatTemplateConfigSource:
    """`None` leaves the template unset, and explicit paths must be readable."""

    def test_invalid_template_raises(self) -> None:
        with pytest.raises(VLLMValidationError, match="not a valid chat template type"):
            _make_config(chat_template={"default": "Hello"})

    def test_missing_template_file_raises_with_filename(self, tmp_path: Path) -> None:
        template = tmp_path / "missing.jinja"
        with pytest.raises(FileNotFoundError) as exc:
            _make_config(chat_template=template)
        assert exc.value.filename == str(template)


class TestChatTemplateConfigContentFormat:
    """An explicit request format wins, and `auto` inherits the configured format."""

    def test_auto_without_configured_format_stays_auto(self) -> None:
        assert _make_config().resolve_content_format("auto") == "auto"

    def test_auto_with_configured_format_inherits_it(self) -> None:
        config = _make_config(chat_template_content_format="string")
        assert config.resolve_content_format("auto") == "string"

    def test_explicit_format_overrides_configured_format(self) -> None:
        config = _make_config(chat_template_content_format="string")
        assert config.resolve_content_format("openai") == "openai"

    def test_unknown_configured_format_raises(self) -> None:
        with pytest.raises(ValueError, match="chat_template_content_format"):
            _make_config(chat_template_content_format="opneai")


class TestChatTemplateConfigReasoningEffortMap:
    """Validate key and value types before checking the supported effort names."""

    @pytest.mark.parametrize(
        "effort_map",
        [[("medium", "high")], {1: "high", "ultra": "max"}, {"medium": 1}],
        ids=["list", "mixed_key_types", "non_string_value"],
    )
    def test_malformed_effort_map_raises(self, effort_map: object) -> None:
        with pytest.raises(ValueError, match="mapping reasoning efforts to strings"):
            _make_config(reasoning_effort_map=effort_map)

    def test_unknown_effort_key_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown efforts"):
            _make_config(reasoning_effort_map={"ultra": "max"})


class TestResolveOfflineChatTemplateConfig:
    """The legacy template fills an unset template in the constructor config."""

    @pytest.mark.parametrize(
        ("configured_template", "expected"),
        [(None, "{{ legacy }}"), ("{{ configured }}", "{{ configured }}")],
        ids=["legacy_fallback", "config_wins"],
    )
    def test_legacy_template_only_fills_unset_config_template(
        self, configured_template: str | None, expected: str
    ) -> None:
        config = _make_config(chat_template=configured_template)
        resolved = ChatTemplateConfig.resolve_offline_chat_template_config(
            config, legacy_chat_template="{{ legacy }}"
        )
        assert resolved is not None
        assert resolved.chat_template == expected


# ============================================================================
# validate_chat_template
# ============================================================================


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
                _make_config(trust_request_chat_template=True)
            )
            renderer.set_chat_template_config(None)
        assert renderer.chat_template_config == ChatTemplateConfig()
        with pytest.raises(VLLMValidationError, match="trust-request-chat-template"):
            _call_validate_chat_template(renderer, "template.jinja", None)

    def test_trust_disabled_raises(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(trust_request_chat_template=False)
        )
        with pytest.raises(VLLMValidationError):
            _call_validate_chat_template(renderer, "template.jinja", None)


class TestValidateChatTemplateEnableThinking:
    """Only booleans and None are valid, even without a custom template."""

    @pytest.mark.parametrize("value", [0, "false"])
    def test_non_boolean_value_raises(self, make_renderer, value) -> None:
        renderer = make_renderer()
        with pytest.raises(VLLMValidationError, match="enable_thinking"):
            _call_validate_chat_template(renderer, None, {"enable_thinking": value})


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


class TestResolveChatParamsMediaIOKwargs:
    """Filter startup-only video options regardless of other defaults."""

    def test_configured_gpu_backend_survives_request(self, make_renderer) -> None:
        renderer = make_renderer()
        renderer.model_config.multimodal_config = MultiModalConfig(
            media_io_kwargs={"video": {"backend": "deepstream", "pool_size": 2}}
        )
        request = _make_chat_params(
            media_io_kwargs={"video": {"backend": "deepstream", "pool_size": 4}}
        )
        resolved = _call_resolve(renderer, request)
        assert resolved.media_io_kwargs == {
            "video": {"backend": "deepstream", "pool_size": 2}
        }

    @pytest.mark.parametrize("media_io_kwargs", [None, {}])
    def test_empty_media_io_kwargs_resolve_to_none(
        self, make_renderer, media_io_kwargs
    ) -> None:
        request = _make_chat_params(media_io_kwargs=media_io_kwargs)
        assert _call_resolve(make_renderer(), request).media_io_kwargs is None

    @pytest.mark.parametrize(
        "defaults",
        [
            {},
            {"template_kwargs": {"tools": []}},
            {"mm_processor_kwargs": {"crop": True}},
        ],
        ids=["none", "template", "processor"],
    )
    def test_video_request_drops_only_startup_options(
        self, make_renderer, defaults
    ) -> None:
        request = _make_chat_params(
            media_io_kwargs={"video": {"num_frames": 8, "max_width": 512}}
        )
        resolved = _call_resolve(make_renderer(), request, **defaults)

        assert resolved.media_io_kwargs == {"video": {"num_frames": 8}}
        assert request.media_io_kwargs == {"video": {"num_frames": 8, "max_width": 512}}


class TestResolveChatParamsReasoningEffort:
    """Top-level effort takes precedence and is resolved into template kwargs."""

    @pytest.mark.parametrize(("effort", "expected"), [(None, "low"), ("high", "high")])
    def test_top_level_effort_overrides_template_effort_when_set(
        self, make_renderer, effort: str | None, expected: str
    ) -> None:
        request = _make_chat_params(
            reasoning_effort=effort,
            chat_template_kwargs={"reasoning_effort": "low"},
        )
        resolved = _call_resolve(make_renderer(), request)

        kwargs = resolved.get_apply_chat_template_kwargs()
        assert kwargs["reasoning_effort"] == expected
        assert not hasattr(resolved, "reasoning_effort")
        assert request.reasoning_effort == effort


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

    def test_invalid_request_format_rejected(self, make_renderer) -> None:
        renderer = make_renderer()
        params = _make_chat_params(chat_template_content_format="invalid")
        with pytest.raises(ValueError, match="chat_template_content_format"):
            _call_resolve(renderer, params)

    def test_auto_without_config_stays_auto(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = _call_resolve(
            renderer, _make_chat_params(chat_template_content_format="auto")
        )
        assert resolved.chat_template_content_format == "auto"


@pytest.mark.parametrize(
    "renderer_cls, continue_final, role",
    [
        (HfRenderer, False, "assistant"),
        (DeepseekV4Renderer, True, "bot"),
        (DeepseekV41Renderer, False, "assistant"),
        (ErgoRenderer, False, "bot"),
        (ErgoRenderer, True, "assistant"),
        (MistralRenderer, False, "bot"),
        (MistralRenderer, True, "assistant"),
    ],
)
def test_response_role_follows_renderer(renderer_cls, continue_final, role):
    renderer = renderer_cls(create_test_vllm_config(), tokenizer=None)
    try:
        renderer.set_chat_template_config(
            ChatTemplateConfig(
                default_chat_template_kwargs={"add_generation_prompt": False}
            )
        )
        online = OnlineRenderer(renderer.model_config, renderer, request_logger=None)
        request = ChatCompletionRequest(
            messages=[{"role": "assistant", "content": "prefix"}],
            continue_final_message=continue_final,
        )
        assert online.get_chat_response_role(request, "bot") == role
    finally:
        renderer.shutdown()


class TestResolveChatParamsTemplateKwargs:
    """Request kwargs override resolver kwargs and config defaults when set."""

    def test_task_default_must_be_boolean(self) -> None:
        with pytest.raises(TypeError, match="default_add_generation_prompt"):
            RawChatParams(default_add_generation_prompt=None)  # type: ignore[arg-type]

    def test_implicit_generation_prompt(self, make_renderer) -> None:
        request = RawChatParams(chat_template_kwargs=None)
        resolved = _call_resolve(make_renderer(), request)

        assert isinstance(resolved, ChatParams)
        assert resolved.chat_template_kwargs == _DEFAULT_FLAGS
        assert resolved.add_generation_prompt is True
        assert resolved.continue_final_message is False
        kwargs = resolved.get_apply_chat_template_kwargs()
        assert kwargs["add_generation_prompt"] is True
        assert kwargs["continue_final_message"] is False

    def test_flags_use_merged_kwargs(self, make_renderer) -> None:
        defaults = {"add_generation_prompt": True, "continue_final_message": True}
        config = _make_config(default_chat_template_kwargs=defaults)
        renderer = make_renderer(chat_template_config=config)
        overrides = {"add_generation_prompt": False, "continue_final_message": None}
        request = RawChatParams(chat_template_kwargs=overrides)
        resolved = _call_resolve(renderer, request)

        assert resolved.add_generation_prompt is False
        assert resolved.continue_final_message is True
        kwargs = resolved.get_apply_chat_template_kwargs()
        assert kwargs["add_generation_prompt"] is False
        assert kwargs["continue_final_message"] is True
        assert overrides["continue_final_message"] is None

    @pytest.mark.parametrize(
        ("request_flags", "expected"),
        [
            ({"default_add_generation_prompt": False}, (False, False)),
            ({"default_add_generation_prompt": True}, (True, False)),
            (
                {
                    "default_add_generation_prompt": False,
                    "chat_template_kwargs": {"add_generation_prompt": True},
                },
                (True, False),
            ),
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
        ],
    )
    def test_generation_flags(self, make_renderer, request_flags, expected) -> None:
        resolved = _call_resolve(make_renderer(), RawChatParams(**request_flags))
        add_prompt, continue_final = expected
        assert resolved.add_generation_prompt is add_prompt
        assert resolved.continue_final_message is continue_final
        kwargs = resolved.get_apply_chat_template_kwargs()
        assert kwargs["add_generation_prompt"] is add_prompt
        assert kwargs["continue_final_message"] is continue_final

    @pytest.mark.parametrize("value", [None, "auto"])
    def test_unset_generation_defaults(self, make_renderer, value) -> None:
        defaults = {"add_generation_prompt": value, "continue_final_message": value}
        config = _make_config(default_chat_template_kwargs=defaults)
        renderer = make_renderer(chat_template_config=config)
        resolved = _call_resolve(renderer, RawChatParams())
        assert resolved.chat_template_kwargs == _DEFAULT_FLAGS

    @pytest.mark.parametrize(
        "name", ["add_generation_prompt", "continue_final_message"]
    )
    @pytest.mark.parametrize("value", [1, "false", []])
    def test_invalid_generation_flag(self, make_renderer, name, value) -> None:
        request = RawChatParams(chat_template_kwargs={name: value})
        with pytest.raises(VLLMValidationError, match=name):
            _call_resolve(make_renderer(), request)

    def test_continuation_conflicts_with_server_prompt(self, make_renderer) -> None:
        config = _make_config(
            default_chat_template_kwargs={"add_generation_prompt": True}
        )
        renderer = make_renderer(chat_template_config=config)
        request = RawChatParams(continue_final_message=True)
        with pytest.raises(VLLMValidationError, match="Cannot set both"):
            _call_resolve(renderer, request)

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

    def test_array_kwarg_overrides_config_default(self, make_renderer) -> None:
        renderer = make_renderer(
            chat_template_config=_make_config(
                default_chat_template_kwargs={"suffix": ["default"]}
            )
        )
        suffix = np.array(["explicit", "override"])
        resolved = _call_resolve(
            renderer, _make_chat_params(chat_template_kwargs={"suffix": suffix})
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
            chat_template_config=_make_config(
                default_chat_template_kwargs={"enable_thinking": True}
            )
        )
        resolved = _call_resolve(
            renderer, _make_chat_params(chat_template_kwargs={"enable_thinking": value})
        )
        assert resolved.chat_template_kwargs["enable_thinking"] is expected

    @pytest.mark.parametrize("value", [None, "auto"])
    def test_unset_request_kwarg_dropped_without_defaults(
        self, make_renderer, value: str | None
    ) -> None:
        renderer = make_renderer()
        resolved = _call_resolve(
            renderer,
            _make_chat_params(chat_template_kwargs={"mode": value}),
        )
        assert resolved.chat_template_kwargs == _DEFAULT_FLAGS


class TestResolveChatParamsMMProcessorKwargs:
    """Request overrides and processor defaults are merged recursively."""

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
            _make_chat_params(mm_processor_kwargs={"image": {"size": 2}}),
            mm_processor_kwargs={"image": {"size": 1, "crop": True}},
        )
        assert resolved.mm_processor_kwargs == {"image": {"size": 2, "crop": True}}
