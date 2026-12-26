# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Nemotron-Nano-VL's multimodal preprocessing kwargs."""

from collections.abc import Mapping

import pytest
import torch
from PIL import Image
from transformers import PreTrainedConfig

from vllm.model_executor.models.nemotron_vl import LlamaNemotronVLChatModel
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.image import rescale_image_size
from vllm.multimodal.processing import BaseMultiModalProcessor

from ....conftest import ImageTestAssets
from ...utils import build_model_context


class _StubChatModel:
    """Carries only the two attributes the LoRA token helpers read from
    `self`, so the real methods can be exercised without constructing
    the full `nn.Module` (vision tower, language model, etc.)."""

    num_image_token: int
    patch_tokens: int


get_num_mm_encoder_tokens = LlamaNemotronVLChatModel.get_num_mm_encoder_tokens
get_num_mm_connector_tokens = LlamaNemotronVLChatModel.get_num_mm_connector_tokens


@pytest.mark.parametrize("model_id", ["nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1"])
def test_mm_lora_token_counts_match_real_config(model_id):
    """The helpers must invert each other's tile-level scaling using values
    derived from the real HF config. Unlike InternVL, the vision features
    contain no CLS token (`extract_feature` reshapes the full sequence to
    an h x w grid), so encoder tokens are exactly `patch_tokens` per tile."""
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 1})
    config = ctx.model_config.hf_config

    image_size = config.force_image_size or config.vision_config.image_size
    patch_tokens = (image_size // config.vision_config.patch_size) ** 2
    num_image_token = int(patch_tokens * config.downsample_ratio**2)

    stub = _StubChatModel()
    stub.patch_tokens = patch_tokens
    stub.num_image_token = num_image_token

    for num_tiles in (1, 2, 5, 13):
        num_llm_tokens = num_tiles * num_image_token

        encoder_tokens = get_num_mm_encoder_tokens(stub, num_llm_tokens)
        assert encoder_tokens == num_tiles * patch_tokens

        connector_tokens = get_num_mm_connector_tokens(stub, encoder_tokens)
        assert connector_tokens == num_llm_tokens


@pytest.mark.parametrize(
    ("patch_tokens", "num_image_token", "num_tiles"),
    [
        (1024, 256, 1),  # Llama-3.1-Nemotron-Nano-VL-8B-V1: (512/16)^2, ratio 0.5
        (1024, 256, 12),  # max_dynamic_patch tiles + thumbnail
        (576, 144, 3),  # 24x24 grid (e.g. 336/14 towers), ratio 0.5
    ],
)
def test_mm_lora_token_counts_roundtrip(patch_tokens, num_image_token, num_tiles):
    stub = _StubChatModel()
    stub.patch_tokens = patch_tokens
    stub.num_image_token = num_image_token

    num_llm_tokens = num_tiles * num_image_token

    encoder_tokens = get_num_mm_encoder_tokens(stub, num_llm_tokens)
    assert encoder_tokens == num_tiles * patch_tokens

    connector_tokens = get_num_mm_connector_tokens(stub, encoder_tokens)
    assert connector_tokens == num_llm_tokens


def test_mm_lora_token_counts_zero():
    stub = _StubChatModel()
    stub.patch_tokens = 1024
    stub.num_image_token = 256

    assert get_num_mm_encoder_tokens(stub, 0) == 0
    assert get_num_mm_connector_tokens(stub, 0) == 0


def _get_expected_num_patches(
    config: PreTrainedConfig,
    image: Image.Image,
    num_imgs: int,
    min_num: int,
    max_num: int,
):
    from vllm.transformers_utils.processors.nemotron_vl import (
        calculate_nemotron_vl_targets,
        get_nemotron_vl_target_ratios,
    )

    width, height = image.size

    blocks, _, _ = calculate_nemotron_vl_targets(
        orig_width=width * 2,
        orig_height=height * 2,
        target_ratios=get_nemotron_vl_target_ratios(
            min_num,
            max_num,
        ),
        image_size=config.force_image_size,
        use_thumbnail=False,
    )
    expected_num_patches = blocks

    if config.use_thumbnail and expected_num_patches > 1:
        expected_num_patches += 1

    return expected_num_patches


def _run_check(
    processor: BaseMultiModalProcessor,
    images: list[Image.Image],
    min_num: int,
    max_num: int,
    mm_processor_kwargs: Mapping[str, object],
):
    tokenizer = processor.info.get_tokenizer()
    config = processor.info.get_hf_config()
    image_processor = processor.info.get_image_processor()

    config.use_thumbnail = image_processor.use_thumbnail
    prompt = "<image>" * len(images)
    mm_data = {"image": images}

    total_expected_num_patches = sum(
        _get_expected_num_patches(config, image, len(images), min_num, max_num)
        for image in images
    )
    print(total_expected_num_patches)
    processed_inputs = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs=mm_processor_kwargs,
    )

    # Ensure we have the right number of placeholders per num_crops size
    image_token_id = tokenizer.convert_tokens_to_ids("<image>")
    img_tok_count = processed_inputs["prompt_token_ids"].count(image_token_id)
    pixel_values = processed_inputs["mm_kwargs"].get_data()["pixel_values_flat"]
    assert isinstance(pixel_values, torch.Tensor)
    pixel_shape = pixel_values.shape
    print("Image token count:", img_tok_count, "Pixel shape:", pixel_shape)
    assert img_tok_count == 256 * total_expected_num_patches
    assert pixel_shape[0] == total_expected_num_patches


@pytest.mark.parametrize("model_id", ["nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1"])
@pytest.mark.parametrize(
    "size_factors",
    [
        # Single-scale
        [1.0],
        # Single-scale, batched
        [1.0, 1.0, 1.0],
        # Multi-scale
        [0.25, 0.5, 1.0],
        [4.0, 2.0, 1.0],
    ],
)
@pytest.mark.parametrize(
    ("min_dynamic_patch", "max_dynamic_patch"),
    [(1, 1), (1, 2), (1, 4), (1, 8), (2, 4), (4, 8)],
)
@pytest.mark.parametrize("dynamic_image_size", [True, False])
@pytest.mark.parametrize("kwargs_on_init", [True, False])
def test_processor_override(
    model_id: str,
    image_assets: ImageTestAssets,
    size_factors: list[int],
    min_dynamic_patch: int,
    max_dynamic_patch: int,
    dynamic_image_size: bool | None,
    kwargs_on_init: bool,
):
    mm_processor_kwargs = {
        "min_dynamic_patch": min_dynamic_patch,
        "max_dynamic_patch": max_dynamic_patch,
        "dynamic_image_size": dynamic_image_size,
    }

    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=mm_processor_kwargs if kwargs_on_init else None,
        limit_mm_per_prompt={"image": len(size_factors)},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    hf_processor_mm_kwargs = {} if kwargs_on_init else mm_processor_kwargs

    min_num = min_dynamic_patch if dynamic_image_size else 1
    max_num = max_dynamic_patch if dynamic_image_size else 1

    _run_check(
        processor,
        [rescale_image_size(image_assets[0].pil_image, f) for f in size_factors],
        min_num,
        max_num,
        hf_processor_mm_kwargs,
    )
