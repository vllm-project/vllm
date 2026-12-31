# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Processing tests for Nemotron Parse 3.5."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import BatchFeature

from vllm.model_executor.models.nemotron_parse3_5 import (
    NemotronParseProcessingInfo,
    RadioMBartPrefixMultiModalProcessor,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.processing import BaseProcessingInfo

from ...utils import build_model_context


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    ("content_hw", "processor_kwargs"),
    [
        (None, {}),
        ([17, 65], {"content_hw": [17, 65]}),
        ([17, 65], {"images_kwargs": {"content_hw": [17, 65]}}),
    ],
)
def test_device_patches_match_checkpoint_processor(
    content_hw: list[int] | None, processor_kwargs: dict[str, object]
) -> None:
    ctx = build_model_context(
        "nvidia/Nemotron-3.5-Parse",
        limit_mm_per_prompt={"image": 1},
        model_config_kwargs={"mm_device_do_normalize": True},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    image_processor = processor.info.get_hf_processor().image_processor
    height, width = (32, 128) if content_hw else (470, 310)
    pixels = np.random.default_rng(0).integers(
        0, 256, (height, width, 3), dtype=np.uint8
    )
    image = Image.fromarray(pixels)
    expected = image_processor(
        [image],
        return_tensors="pt",
        **({"content_hw": content_hw} if content_hw else {}),
    )
    mm_items = processor.info.parse_mm_data({"image": [image]})
    actual = processor([1], mm_items=mm_items, hf_processor_mm_kwargs=processor_kwargs)[
        "mm_kwargs"
    ].get_data()

    mean = torch.tensor(image_processor.image_mean).view(1, 3, 1)
    std = torch.tensor(image_processor.image_std).view(1, 3, 1)
    expected_float = expected["pixel_values"].reshape(-1, 3, 256)
    expected_bytes = ((expected_float * std + mean) * 255).round().to(torch.uint8)
    assert actual["pixel_values"].dtype == torch.uint8
    torch.testing.assert_close(
        actual["pixel_values"],
        expected_bytes.reshape_as(actual["pixel_values"]),
        rtol=0,
        atol=0,
    )
    weight = (1 / (255 * std)).to(torch.float32)
    bias = (-mean / std).to(torch.float32)
    normalized = actual["pixel_values"].reshape(-1, 3, 256) * weight + bias
    torch.testing.assert_close(normalized, expected_float, rtol=0, atol=5e-7)
    torch.testing.assert_close(
        normalized.to(torch.bfloat16),
        expected_float.to(torch.bfloat16),
        rtol=0,
        atol=0,
    )
    for name in ("image_sizes", "content_sizes"):
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("navit_packing", False),
        ("navit_coordinate_frame", "canvas"),
        ("navit_padding_mode", "center"),
        ("do_normalize", False),
    ],
)
def test_causal_prefix_rejects_incompatible_processor_settings(
    monkeypatch: pytest.MonkeyPatch, setting: str, value: object
) -> None:
    image_processor = SimpleNamespace(
        navit_packing=True,
        navit_coordinate_frame="content_normalized",
        navit_padding_mode="top_left_white",
        do_normalize=True,
    )
    setattr(image_processor, setting, value)
    monkeypatch.setattr(
        BaseProcessingInfo,
        "get_hf_processor",
        lambda self, **kwargs: SimpleNamespace(image_processor=image_processor),
    )
    info = NemotronParseProcessingInfo.__new__(NemotronParseProcessingInfo)
    monkeypatch.setattr(
        info,
        "get_hf_config",
        lambda: SimpleNamespace(navit_packing=True),
    )

    with pytest.raises(ValueError, match=f"requires {setting}="):
        info.get_hf_processor()


def test_causal_prefix_fields_config_handles_empty_cached_hf_inputs() -> None:
    processor = RadioMBartPrefixMultiModalProcessor.__new__(
        RadioMBartPrefixMultiModalProcessor
    )
    processor.info = SimpleNamespace(
        get_hf_config=lambda: SimpleNamespace(encoder=SimpleNamespace(patch_size=16))
    )

    fields = processor._get_mm_fields_config(BatchFeature(), {})

    assert getattr(fields["pixel_values"].field, "slices") == []  # noqa: B009


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    "model_id", ["nvidia/NVIDIA-Nemotron-Parse-v1.2", "nvidia/Nemotron-3.5-Parse"]
)
def test_generate_request_with_image_embeds_is_rejected(model_id: str) -> None:
    """The model cannot encode `image_embeds`, so `/inference/v1/generate` has to
    reject them before they reach the engine."""
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    mm_items = processor.info.parse_mm_data({"image": [Image.new("RGB", (310, 470))]})
    (item,) = processor([1], mm_items=mm_items)["mm_kwargs"]["image"]
    assert item is not None

    def validate():
        processor.validate_preprocessed_item(
            "image",
            item,
            placeholder_length=1,
            metadata_only=False,
            allow_metadata_only=False,
        )

    validate()

    item["image_embeds"] = item["pixel_values"]
    with pytest.raises(ValueError, match="image_embeds is not supported"):
        validate()
