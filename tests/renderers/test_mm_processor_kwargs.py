# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
from types import SimpleNamespace
from typing import TypedDict

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import TokenizersBackend

from tests.models.utils import build_model_context
from vllm.config.multimodal import MultiModalConfig
from vllm.exceptions import VLLMValidationError
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.processing.context import (
    BaseProcessingInfo,
    InputProcessingContext,
)
from vllm.renderers.hf import HfRenderer
from vllm.renderers.mm_processor_kwargs import _resolve_mm_processor_kwargs
from vllm.renderers.params import ChatParams, MMParams
from vllm.renderers.types import ChatTemplateConfig, MultiModalPreprocessingConfig

pytestmark = pytest.mark.cpu_test


def test_merge_mm_processor_kwargs_scoped_precedence():
    configured = {
        "size": {
            "shortest_edge": 64,
            "longest_edge": 512,
        },
        "do_resize": True,
        "padding": False,
        "images_kwargs": {
            "size": {"longest_edge": 1024},
            "do_resize": False,
        },
        "videos_kwargs": {
            "size": {"longest_edge": 2048},
        },
    }
    inference = {
        "size": {"shortest_edge": 128},
        "do_resize": True,
        "images_kwargs": {
            "size": {"shortest_edge": 256},
        },
    }

    mm_config = MultiModalConfig(
        mm_processor_kwargs=configured,
        mm_device_do_normalize=False,
    )
    config = MultiModalPreprocessingConfig(mm_config)

    assert config.resolve_mm_processor_kwargs(inference) == {
        "size": {
            "shortest_edge": 128,
            "longest_edge": 512,
        },
        "do_resize": True,
        "padding": False,
        "images_kwargs": {
            "size": {
                "shortest_edge": 256,
                "longest_edge": 1024,
            },
            "do_resize": True,
        },
        "videos_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 2048,
            },
        },
    }


def test_merge_mm_processor_kwargs_preserves_scoped_siblings_and_precedence():
    mm_config = MultiModalConfig(
        mm_processor_kwargs={
            "size": {
                "shortest_edge": 100,
                "longest_edge": 1000,
            },
            "videos_kwargs": {
                "fps": 2,
                "size": {"longest_edge": 1200},
            },
        },
        mm_device_do_normalize=False,
    )
    config = MultiModalPreprocessingConfig(mm_config)

    assert config.resolve_mm_processor_kwargs(
        {
            "size": {"longest_edge": 1800},
            "videos_kwargs": {
                "size": {"shortest_edge": 200},
            },
        }
    ) == {
        "size": {
            "shortest_edge": 100,
            "longest_edge": 1800,
        },
        "videos_kwargs": {
            "fps": 2,
            "size": {
                "shortest_edge": 200,
                "longest_edge": 1800,
            },
        },
    }


def test_merge_mm_processor_kwargs_mapping_vs_replacement():
    mm_config = MultiModalConfig(
        mm_processor_kwargs={
            "size": {"shortest_edge": 64},
            "images_kwargs": {"size": {"longest_edge": 1024}},
        },
        mm_device_do_normalize=False,
    )
    config = MultiModalPreprocessingConfig(mm_config)

    assert config.resolve_mm_processor_kwargs({"size": 7}) == {
        "size": 7,
        "images_kwargs": {"size": 7},
    }
    assert config.resolve_mm_processor_kwargs({"size": {}}) == {
        "size": {"shortest_edge": 64},
        "images_kwargs": {
            "size": {
                "shortest_edge": 64,
                "longest_edge": 1024,
            },
        },
    }


_EMPTY_IMAGE_SCOPE_KWARGS: tuple[dict[str, object], ...] = (
    {},
    {"images_kwargs": None},
    {"images_kwargs": {}},
)


@pytest.mark.parametrize("configured", _EMPTY_IMAGE_SCOPE_KWARGS)
@pytest.mark.parametrize("inference", _EMPTY_IMAGE_SCOPE_KWARGS)
def test_merge_mm_processor_kwargs_empty_scopes_are_absent(
    configured: dict[str, object],
    inference: dict[str, object],
):
    mm_config = MultiModalConfig(
        mm_processor_kwargs=configured,
        mm_device_do_normalize=False,
    )
    config = MultiModalPreprocessingConfig(mm_config)

    assert config.resolve_mm_processor_kwargs(inference) == {}


@pytest.mark.parametrize("empty_inference", _EMPTY_IMAGE_SCOPE_KWARGS)
def test_merge_mm_processor_kwargs_empty_inference_scope_preserves_config_merge(
    empty_inference: dict[str, object],
):
    mm_config = MultiModalConfig(
        mm_processor_kwargs={
            "images_kwargs": {
                "size": {
                    "shortest_edge": 64,
                    "longest_edge": 512,
                },
            },
        },
        mm_device_do_normalize=False,
    )
    config = MultiModalPreprocessingConfig(mm_config)
    inference = {
        "size": {"shortest_edge": 128},
        **empty_inference,
    }

    assert config.resolve_mm_processor_kwargs(inference) == {
        "size": {"shortest_edge": 128},
        "images_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 512,
            },
        },
    }


@pytest.mark.parametrize("empty_config", _EMPTY_IMAGE_SCOPE_KWARGS)
def test_merge_mm_processor_kwargs_empty_config_scope_allows_inference_merge(
    empty_config: dict[str, object],
):
    mm_config = MultiModalConfig(
        mm_processor_kwargs={
            "size": {"longest_edge": 512},
            **empty_config,
        },
        mm_device_do_normalize=False,
    )
    config = MultiModalPreprocessingConfig(mm_config)

    assert config.resolve_mm_processor_kwargs(
        {
            "size": {"shortest_edge": 128},
            "images_kwargs": {"size": {"longest_edge": 1024}},
        }
    ) == {
        "size": {
            "shortest_edge": 128,
            "longest_edge": 512,
        },
        "images_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 1024,
            },
        },
    }


@pytest.mark.parametrize("non_mapping_scope", [False, 0, "", [], 123])
def test_merge_mm_processor_kwargs_falsey_non_mapping_scopes_are_not_empty(
    non_mapping_scope: object,
):
    mm_config = MultiModalConfig(
        mm_processor_kwargs={"images_kwargs": non_mapping_scope},
        mm_device_do_normalize=False,
    )
    config = MultiModalPreprocessingConfig(mm_config)

    for empty_inference in _EMPTY_IMAGE_SCOPE_KWARGS:
        assert config.resolve_mm_processor_kwargs(empty_inference) == {
            "images_kwargs": non_mapping_scope
        }


@pytest.mark.parametrize(
    ("configured_scope", "inference_scope", "expected_scope"),
    [
        (123, {"size": {"shortest_edge": 128}}, {"size": {"shortest_edge": 128}}),
        ({"size": {"shortest_edge": 64}}, 123, 123),
        (123, 456, 456),
    ],
)
def test_merge_mm_processor_kwargs_non_mapping_scope_precedence(
    configured_scope: object,
    inference_scope: object,
    expected_scope: object,
):
    mm_config = MultiModalConfig(
        mm_processor_kwargs={"images_kwargs": configured_scope},
        mm_device_do_normalize=False,
    )
    config = MultiModalPreprocessingConfig(mm_config)

    merged = config.resolve_mm_processor_kwargs({"images_kwargs": inference_scope})

    assert merged["images_kwargs"] == expected_scope


def test_merge_mm_processor_kwargs_none_leaf_is_explicit():
    mm_config = MultiModalConfig(mm_device_do_normalize=False)
    config = MultiModalPreprocessingConfig(mm_config)

    merged = config.resolve_mm_processor_kwargs({"images_kwargs": {"do_resize": None}})
    assert merged == {"images_kwargs": {"do_resize": None}}


def test_merge_mm_processor_kwargs_normalize_and_ownership():
    configured: dict[str, object] = {
        "images_kwargs": {
            "size": {"shortest_edge": 64},
        },
    }
    inference: dict[str, object] = {
        "do_normalize": True,
        "do_rescale": True,
        "images_kwargs": {
            "size": {"longest_edge": 1024},
        },
    }
    configured_before = copy.deepcopy(configured)
    inference_before = copy.deepcopy(inference)

    mm_config = MultiModalConfig(
        mm_processor_kwargs=configured,
        mm_device_do_normalize=True,
    )
    config = MultiModalPreprocessingConfig(mm_config)
    merged = config.resolve_mm_processor_kwargs(inference)

    assert merged["do_normalize"] is False
    assert merged["do_rescale"] is False
    assert configured == configured_before
    assert inference == inference_before
    assert config.mm_processor_kwargs == configured_before

    images_kwargs = merged["images_kwargs"]
    assert isinstance(images_kwargs, dict)
    size = images_kwargs["size"]
    assert isinstance(size, dict)
    size["shortest_edge"] = 999

    assert configured == configured_before
    assert inference == inference_before
    assert config.mm_processor_kwargs == configured_before


class _TextProcessorKwargs(TypedDict, total=False):
    padding: bool


class _AudioProcessorKwargs(TypedDict, total=False):
    sampling_rate: int


class _ProcessorKwargs(TypedDict, total=False):
    text_kwargs: _TextProcessorKwargs
    audio_kwargs: _AudioProcessorKwargs


class _ImageProcessorKwargs(TypedDict, total=False):
    size: dict[str, int]
    min_pixels: int


class _VideoProcessorKwargs(TypedDict, total=False):
    size: dict[str, int]
    fps: float


@pytest.mark.parametrize(
    ("supported_mm_limits", "processor", "expected"),
    [
        (
            {"image": None, "video": None},
            SimpleNamespace(
                valid_processor_kwargs=_ProcessorKwargs,
                image_processor=SimpleNamespace(valid_kwargs=_ImageProcessorKwargs),
                video_processor=SimpleNamespace(valid_kwargs=_VideoProcessorKwargs),
            ),
            {
                "text_kwargs": {"padding"},
                "images_kwargs": {"size", "min_pixels"},
                "videos_kwargs": {"size", "fps"},
            },
        ),
        (
            {"image": None},
            SimpleNamespace(
                valid_processor_kwargs=_ProcessorKwargs,
                image_processor=SimpleNamespace(valid_kwargs=_ImageProcessorKwargs),
            ),
            {
                "text_kwargs": {"padding"},
                "images_kwargs": {"size", "min_pixels"},
            },
        ),
        (
            {"audio": None},
            SimpleNamespace(valid_processor_kwargs=_ProcessorKwargs),
            {
                "text_kwargs": {"padding"},
                "audio_kwargs": {"sampling_rate"},
            },
        ),
    ],
)
def test_get_supported_mm_processor_kwargs_uses_supported_modalities(
    monkeypatch: pytest.MonkeyPatch,
    supported_mm_limits: dict[str, int | None],
    processor: SimpleNamespace,
    expected: dict[str, set[str]],
) -> None:
    info = BaseProcessingInfo(SimpleNamespace())
    info.__dict__["supported_mm_limits"] = supported_mm_limits
    monkeypatch.setattr(info, "get_hf_processor", lambda **_: processor)

    assert info.get_supported_mm_processor_kwargs() == expected


def test_supported_mm_processor_kwargs_is_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info = BaseProcessingInfo(SimpleNamespace())
    expected = {"images_kwargs": {"size"}}
    calls = 0

    def get_supported_mm_processor_kwargs() -> dict[str, set[str]]:
        nonlocal calls
        calls += 1
        return expected

    monkeypatch.setattr(
        info,
        "get_supported_mm_processor_kwargs",
        get_supported_mm_processor_kwargs,
    )

    first = info.supported_mm_processor_kwargs
    second = info.supported_mm_processor_kwargs

    assert first is expected
    assert second is first
    assert calls == 1


def test_effective_mm_processor_kwargs_fill_in_processor_defaults():
    ctx = build_model_context(
        "Qwen/Qwen2-VL-2B-Instruct",
        mm_processor_kwargs={"videos_kwargs": {"fps": 1.0}},
    )
    info = MULTIMODAL_REGISTRY.create_processor(ctx.model_config).info
    hf_processor = info.get_hf_processor()

    effective = info._get_effective_mm_processor_kwargs({})
    merged = info._merge_and_resolve_mm_processor_kwargs({})

    assert effective["videos_kwargs"]["fps"] == 1.0
    assert (
        effective["videos_kwargs"]["temporal_patch_size"]
        == hf_processor.video_processor.temporal_patch_size
    )
    assert (
        effective["images_kwargs"]["merge_size"]
        == hf_processor.image_processor.merge_size
    )
    assert "temporal_patch_size" not in merged["videos_kwargs"]


def test_effective_mm_processor_kwargs_apply_processor_level_defaults():
    ctx = build_model_context("OpenGVLab/InternVL3-1B-hf")
    info = MULTIMODAL_REGISTRY.create_processor(ctx.model_config).info

    effective = info._get_effective_mm_processor_kwargs({})

    assert info.get_hf_processor().image_processor.crop_to_patches is False
    assert effective["images_kwargs"]["crop_to_patches"] is True


def test_resolve_mm_processor_kwargs_routes_supported_flat_kwargs():
    kwargs = {
        "size": {"shortest_edge": 64},
        "padding": True,
        "sampling_rate": 16000,
        "unknown": "keep",
        "images_kwargs": {
            "size": {"longest_edge": 1024},
            "custom_image_kwarg": "keep",
        },
    }
    kwargs_before = copy.deepcopy(kwargs)

    resolved = _resolve_mm_processor_kwargs(
        kwargs,
        supported_mm_processor_kwargs={
            "text_kwargs": {"padding"},
            "images_kwargs": {"size"},
            "videos_kwargs": {"size"},
            "audio_kwargs": {"sampling_rate"},
        },
    )

    assert resolved == {
        "unknown": "keep",
        "text_kwargs": {"padding": True},
        "images_kwargs": {
            "size": {
                "shortest_edge": 64,
                "longest_edge": 1024,
            },
            "custom_image_kwarg": "keep",
        },
        "videos_kwargs": {
            "size": {"shortest_edge": 64},
        },
        "audio_kwargs": {"sampling_rate": 16000},
    }
    assert kwargs == kwargs_before

    video_kwargs = resolved["videos_kwargs"]
    image_kwargs = resolved["images_kwargs"]
    assert isinstance(video_kwargs, dict)
    assert isinstance(image_kwargs, dict)
    video_size = video_kwargs["size"]
    image_size = image_kwargs["size"]
    assert isinstance(video_size, dict)
    assert isinstance(image_size, dict)
    video_size["shortest_edge"] = 999

    assert image_size["shortest_edge"] == 64
    assert kwargs == kwargs_before


def test_resolve_mm_processor_kwargs_rejects_non_mapping_destination_scope():
    with pytest.raises(TypeError, match="images_kwargs"):
        _resolve_mm_processor_kwargs(
            {
                "size": {"shortest_edge": 64},
                "images_kwargs": 123,
            },
            supported_mm_processor_kwargs={
                "images_kwargs": {"size"},
            },
        )


def test_resolve_mm_processor_kwargs_without_schema_deduplicates_existing_scopes():
    kwargs = {
        "size": {"shortest_edge": 64},
        "num_frames": 16,
        "fps": 4,
        "images_kwargs": {
            "size": {"longest_edge": 1024},
        },
        "videos_kwargs": {
            "num_frames": 8,
        },
        "audio_kwargs": 123,
        "common_kwargs": {
            "fps": 2,
        },
    }
    kwargs_before = copy.deepcopy(kwargs)

    resolved = _resolve_mm_processor_kwargs(kwargs)

    assert resolved == {
        "fps": 4,
        "images_kwargs": {
            "size": {"longest_edge": 1024},
        },
        "videos_kwargs": {
            "num_frames": 8,
        },
        "audio_kwargs": 123,
        "common_kwargs": {
            "fps": 2,
        },
    }
    assert kwargs == kwargs_before
    assert "text_kwargs" not in resolved


@pytest.mark.parametrize(
    "inference_kwargs",
    [
        {"size": {"shortest_edge": 128}},
        {"size": {"shortest_edge": 128}, "images_kwargs": None},
        {"size": {"shortest_edge": 128}, "images_kwargs": {}},
    ],
)
def test_get_merged_mm_kwargs_treats_empty_scopes_as_absent_before_routing(
    inference_kwargs: dict[str, object],
):
    mm_config = MultiModalConfig(
        mm_processor_kwargs={
            "size": {
                "shortest_edge": 64,
                "longest_edge": 512,
            },
            "images_kwargs": {
                "size": {"longest_edge": 1024},
            },
        },
        mm_device_do_normalize=False,
    )
    model_config = SimpleNamespace(get_multimodal_config=lambda: mm_config)
    ctx = InputProcessingContext(model_config, tokenizer=None)

    merged = ctx.get_merged_mm_kwargs(
        inference_kwargs,
        supported_mm_processor_kwargs={
            "images_kwargs": {"size"},
            "videos_kwargs": {"size"},
        },
    )

    assert merged == {
        "images_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 1024,
            },
        },
        "videos_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 512,
            },
        },
    }


def test_get_merged_mm_kwargs_merges_before_routing():
    mm_config = MultiModalConfig(
        mm_processor_kwargs={
            "size": {
                "shortest_edge": 64,
                "longest_edge": 512,
            },
            "images_kwargs": {
                "size": {"longest_edge": 1024},
            },
        },
        mm_device_do_normalize=False,
    )
    model_config = SimpleNamespace(get_multimodal_config=lambda: mm_config)
    ctx = InputProcessingContext(model_config, tokenizer=None)

    merged = ctx.get_merged_mm_kwargs(
        {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 768,
            },
            "images_kwargs": {
                "size": {"longest_edge": 2048},
            },
        },
        supported_mm_processor_kwargs={
            "images_kwargs": {"size"},
            "videos_kwargs": {"size"},
        },
    )

    assert merged == {
        "images_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 2048,
            },
        },
        "videos_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 768,
            },
        },
    }


def test_processor_overrides_use_model_defaults_and_keep_explicit_none(make_renderer):
    renderer = make_renderer()
    config = MultiModalPreprocessingConfig(
        mm_config=MultiModalConfig(
            mm_processor_kwargs={"images_kwargs": {"size": 32, "do_resize": True}},
            mm_device_do_normalize=True,
        ),
        raw_mm_processor_kwargs={"size": 16},
    )
    renderer.set_mm_preprocessing_config(config)
    resolved = renderer.resolve_mm_processor_kwargs(
        MMParams(
            mm_processor_kwargs={
                "size": 64,
                "images_kwargs": {"do_resize": None},
                "do_normalize": True,
            }
        )
    )
    assert resolved["images_kwargs"] == {"size": 64, "do_resize": None}
    assert resolved["do_normalize"] is False
    assert resolved["do_rescale"] is False
    assert renderer.resolve_mm_processor_kwargs()["images_kwargs"] == {
        "size": 32,
        "do_resize": True,
    }


def test_processor_overrides_are_request_local():
    defaults = MultiModalConfig(
        mm_processor_kwargs={"size": {"width": 32, "height": 32}},
    )
    config = MultiModalPreprocessingConfig(defaults, trust_request_mm_kwargs=True)
    assert config.resolve_mm_processor_kwargs({"size": {"width": 64}})["size"] == {
        "width": 64,
        "height": 32,
    }
    assert config.resolve_mm_processor_kwargs(None)["size"] == {
        "width": 32,
        "height": 32,
    }


class TestResolveChatParamsMMProcessorKwargs:
    """`mm_processor_kwargs` is forwarded to `ChatParams.with_defaults`."""

    def test_chat_defaults_ignore_nested_unset_values(self) -> None:
        params = ChatParams(
            mm_processor_kwargs={"size": {"width": None, "height": "auto"}}
        )
        defaults = {"size": {"width": 32, "height": 64}}
        resolved = params.with_defaults(default_mm_processor_kwargs=defaults)
        assert resolved.mm_processor_kwargs == defaults

    def test_mm_processor_kwargs_forwarded_when_unset(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = renderer.resolve_chat_params(
            ChatParams(), MMParams(mm_processor_kwargs={"foo": 1})
        )
        assert resolved.mm_processor_kwargs == {"foo": 1}

    def test_mm_processor_kwargs_explicit_not_clobbered(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = renderer.resolve_chat_params(
            ChatParams(mm_processor_kwargs={"bar": 2}),
            MMParams(mm_processor_kwargs={"foo": 1}),
        )
        assert resolved.mm_processor_kwargs is not None
        assert resolved.mm_processor_kwargs.get("bar") == 2


def _call_validate_request_mm_kwargs(
    renderer: HfRenderer,
    *,
    mm_processor_kwargs: dict | None = None,
    media_io_kwargs: dict | None = None,
) -> None:
    renderer.validate_request_mm_kwargs(
        MMParams(
            mm_processor_kwargs=mm_processor_kwargs,
            media_io_kwargs=media_io_kwargs,
        )
    )


@pytest.mark.parametrize("overrides", [None, {}, {"num_crops": 4}])
def test_mm_params_preserve_prompt_defaults_and_cache_salt(make_renderer, overrides):
    renderer = make_renderer()
    prompt = {"prompt_token_ids": [1], "mm_processor_kwargs": {"num_crops": 2}}
    extras = {"cache_salt": "tenant", "mm_processor_kwargs": overrides}
    mm_params, remaining = MMParams.split_prompt_extras(extras)

    assert mm_params.mm_processor_kwargs == overrides
    assert remaining == {"cache_salt": "tenant"}
    assert extras == {"cache_salt": "tenant", "mm_processor_kwargs": overrides}
    renderer._apply_prompt_extras([prompt], remaining, mm_params)
    assert prompt["cache_salt"] == "tenant"
    assert prompt["mm_processor_kwargs"] == (
        {"num_crops": 2} if overrides is None else overrides
    )


def test_explicit_mm_params_take_precedence_over_legacy_extras():
    extras = {
        "mm_processor_kwargs": {"num_crops": 2},
        "media_io_kwargs": {"video": {"num_frames": 8}},
        "cache_salt": "tenant",
    }
    params, remaining = MMParams.split_prompt_extras(
        extras, MMParams(mm_processor_kwargs={})
    )
    assert params == MMParams(
        mm_processor_kwargs={}, media_io_kwargs={"video": {"num_frames": 8}}
    )
    assert remaining == {"cache_salt": "tenant"}


def test_mm_preprocessing_requires_explicit_model_config():
    with pytest.raises(TypeError, match="mm_config"):
        MultiModalPreprocessingConfig()  # type: ignore[call-arg]


def test_fingerprint_updates_when_mm_preprocessing_config_changes(make_renderer):
    from vllm.renderers.fingerprint import RenderFingerprintSettings

    renderer = make_renderer(
        chat_template_config=ChatTemplateConfig(chat_template="{{ messages }}"),
        tokenizer=TokenizersBackend(tokenizer_object=Tokenizer(WordLevel())),
    )
    settings = RenderFingerprintSettings(
        tokenizer_mode="auto",
        config_format="auto",
        trust_remote_code=False,
        reasoning_parser=None,
        exclude_tools_when_tool_choice_none=False,
        hf_overrides=None,
        anthropic_disabled_thinking_effort="none",
    )
    renderer.set_fingerprint_settings(settings)
    before = renderer.fingerprint
    assert before is not None

    renderer.set_mm_preprocessing_config(
        MultiModalPreprocessingConfig(
            mm_config=None,
            raw_mm_processor_kwargs={"max_pixels": 1024},
            raw_media_io_kwargs={"video": {"num_frames": 8}},
        )
    )
    after = renderer.fingerprint
    assert after is not None
    assert after.render_fingerprint != before.render_fingerprint
    flags = after.manifest["flags"]
    assert flags["mm_processor_kwargs"] == {"max_pixels": 1024}
    assert flags["media_io_kwargs"] == {"video": {"num_frames": 8}}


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
