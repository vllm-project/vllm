# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Llama4's multimodal preprocessing kwargs."""

import json

import pytest
import torch

from vllm.distributed.ec_transfer.ec_connector.utils import (
    PlaceholderMetadataResolver,
    collect_ec_item_metadata,
)
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.models.mllama4 import Mllama4ProcessingInfo
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.platforms import current_platform
from vllm.renderers.chat_utils.item_tracker import _get_embeds_data

from ....conftest import ImageTestAssets
from ...utils import build_model_context

_MODEL_ID = "meta-llama/Llama-4-Scout-17B-16E-Instruct"


@pytest.mark.parametrize("model_id", ["meta-llama/Llama-4-Scout-17B-16E-Instruct"])
@pytest.mark.parametrize("mm_processor_kwargs", [{}])
@pytest.mark.parametrize("num_imgs", [1, 5])
@pytest.mark.parametrize("mm_processor_cache_gb", [0, 4])
@pytest.mark.parametrize("tokenized_prompt", [True, False])
def test_processor_override(
    image_assets: ImageTestAssets,
    model_id: str,
    mm_processor_kwargs: dict,
    num_imgs: int,
    mm_processor_cache_gb: int,
    tokenized_prompt: bool,
):
    """Ensure llama4 processor works properly."""
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={"image": num_imgs},
        mm_processor_cache_gb=mm_processor_cache_gb,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    assert isinstance(processor.info, Mllama4ProcessingInfo)
    config = processor.info.get_hf_config()
    tokenizer = processor.info.get_tokenizer()
    hf_processor = processor.info.get_hf_processor()
    vocab = tokenizer.get_vocab()

    prompt = (
        "<|begin_of_text|><|header_start|>user<|header_end|>"
        + "<|image|>" * num_imgs
        + "<|eot|><|header_start|>assistant<|header_end|>"
    )
    mm_data = {
        "image": [
            image_assets[(i % len(image_assets))].pil_image for i in range(num_imgs)
        ]
    }
    if tokenized_prompt:
        prompt = tokenizer.encode(prompt)

    processed_inputs = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs=mm_processor_kwargs,
    )
    mm_data = processed_inputs["mm_kwargs"].get_data()

    # place holder replacements
    prompt_token_ids = processed_inputs["prompt_token_ids"]
    assert prompt_token_ids.count(config.boi_token_index) == num_imgs
    assert prompt_token_ids.count(config.eoi_token_index) == num_imgs
    assert prompt_token_ids.count(vocab[hf_processor.image_token]) == num_imgs
    aspect_ratios = mm_data["aspect_ratios"]
    assert isinstance(aspect_ratios, torch.Tensor)
    num_x_separators = num_y_separators = 0
    for tiles_y, tiles_x in aspect_ratios:
        if tiles_x * tiles_y > 1:
            num_x_separators += (tiles_x - 1) * tiles_y
            num_y_separators += tiles_y
    assert prompt_token_ids.count(vocab[hf_processor.tile_token]) == num_x_separators
    assert (
        prompt_token_ids.count(vocab[hf_processor.tile_global_token])
        == num_y_separators
    )

    # image token offsets
    img_locs = processed_inputs["mm_placeholders"].get("image", [])
    assert len(img_locs) == num_imgs
    assert [img_loc.offset for img_loc in img_locs] == [
        i for i, v in enumerate(prompt_token_ids) if v == config.boi_token_index
    ]

    # patch sizes and masks
    num_patches_per_chunk = processor.info.get_patch_per_chunk(config.vision_config)
    assert (
        prompt_token_ids.count(config.image_token_index)
        == sum(mm_data["patches_per_image"]) * num_patches_per_chunk
    )
    assert len(mm_data["pixel_values"]) == sum(mm_data["patches_per_image"])


@pytest.mark.parametrize("override_max_patches", [False, True])
@pytest.mark.parametrize("with_embeddings", [False, True])
def test_image_metadata_only_roundtrip(
    image_assets: ImageTestAssets, with_embeddings: bool, override_max_patches: bool
):
    """EC metadata reproduces the raw-image prompt without the pixels, also
    when the request raises the tile limit."""
    ctx = build_model_context(
        _MODEL_ID,
        mm_processor_kwargs={"max_patches": 4} if override_max_patches else None,
        limit_mm_per_prompt={"image": 4},
    )
    hf_kwargs = {"max_patches": 8} if override_max_patches else {}
    mm_config = ctx.model_config.multimodal_config
    mm_config.enable_mm_embeds = True
    mm_config.allow_missing_mm_embeddings = True
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    image = image_assets[0].pil_image
    # Multi-tile, wide, single-tile, and a repeat of the first image.
    images = [image, image.resize((2000, 100)), image.resize((100, 100)), image]
    prompt = processor.dummy_inputs.get_dummy_text({"image": len(images)})
    raw = processor(
        prompt,
        mm_items=processor.info.parse_mm_data({"image": images}),
        hf_processor_mm_kwargs=hf_kwargs,
    )
    features = [
        MultiModalFeatureSpec(
            data=item, modality="image", identifier=str(i), mm_position=position
        )
        for i, (item, position) in enumerate(
            zip(raw["mm_kwargs"]["image"], raw["mm_placeholders"]["image"])
        )
    ]
    published = collect_ec_item_metadata(
        features, PlaceholderMetadataResolver(ctx.model_config)
    )
    metadata = json.loads(
        json.dumps([entry["metadata"] for entry in published.values()])
    )
    ratios = raw["mm_kwargs"].get_data()["aspect_ratios"]
    assert isinstance(ratios, torch.Tensor)
    raw_ratios = ratios.tolist()
    assert metadata == [{"aspect_ratios": ratio} for ratio in raw_ratios]
    # Cover both the single-tile and the global-tile branches.
    assert [1, 1] in raw_ratios and any(r != [1, 1] for r in raw_ratios)
    if override_max_patches:
        assert max(rows * cols for rows, cols in raw_ratios) > 4

    if with_embeddings:
        hidden_size = ctx.model_config.get_hidden_size()
        embeddings = [
            torch.full((position.get_num_embeds(), hidden_size), float(i))
            for i, position in enumerate(raw["mm_placeholders"]["image"])
        ]
        metadata = [
            {**item, "image_embeds": embedding}
            for item, embedding in zip(metadata, embeddings)
        ]
    remote_data = _get_embeds_data("image", metadata, processor)
    remote_items = processor.info.parse_mm_data({"image": remote_data})
    remote = processor(prompt, mm_items=remote_items, hf_processor_mm_kwargs=hf_kwargs)
    assert remote["prompt_token_ids"] == raw["prompt_token_ids"]
    assert remote["mm_placeholders"] == raw["mm_placeholders"]
    assert "pixel_values" not in remote["mm_kwargs"].get_data()
    # On an EC miss, only items with embeddings can fall back to local input.
    resolver = PlaceholderMetadataResolver(ctx.model_config)
    for item, position in zip(
        remote["mm_kwargs"]["image"], remote["mm_placeholders"]["image"]
    ):
        feature = MultiModalFeatureSpec(
            data=item, modality="image", identifier="", mm_position=position
        )
        assert resolver.has_encoder_input(feature) == with_embeddings
    if with_embeddings:
        for item, embedding in zip(remote["mm_kwargs"]["image"], embeddings):
            assert item is not None
            torch.testing.assert_close(item["image_embeds"].data, embedding)

    if override_max_patches:
        # Without the request override, the startup limit of 4 tiles applies.
        with pytest.raises(ValueError, match="exceed 4 tiles"):
            processor(prompt, mm_items=remote_items)


@pytest.mark.parametrize("aspect_ratios", [[[0, 1]], [[2, 2, 2]]])
def test_image_metadata_only_rejects_invalid_aspect_ratios(aspect_ratios):
    """Metadata must be positive integer [rows, cols] pairs."""
    ctx = build_model_context(_MODEL_ID, limit_mm_per_prompt={"image": 1})
    ctx.model_config.multimodal_config.allow_missing_mm_embeddings = True
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    with pytest.raises(ValueError, match="aspect_ratios must contain"):
        processor.info.parse_mm_data(
            {"image": {"aspect_ratios": torch.tensor(aspect_ratios)}}
        )


def test_image_metadata_only_rejects_overflowing_aspect_ratios():
    """A tile count that overflows int64 must not pass the tile limit."""
    ctx = build_model_context(_MODEL_ID, limit_mm_per_prompt={"image": 1})
    mm_config = ctx.model_config.multimodal_config
    mm_config.enable_mm_embeds = True
    mm_config.allow_missing_mm_embeddings = True
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    prompt = processor.dummy_inputs.get_dummy_text({"image": 1})
    # The tile count 2**64 wraps to 0 in int64.
    mm_data = {"image": {"aspect_ratios": torch.tensor([[2**32, 2**32]])}}
    with pytest.raises(ValueError, match="too large"):
        processor(prompt, mm_items=processor.info.parse_mm_data(mm_data))


@pytest.mark.parametrize("allow_missing_embeds", [False, True])
@pytest.mark.parametrize(
    "extra",
    [
        {"patches_per_image": torch.tensor(7)},
        {"pixel_values": torch.zeros(7, 3, 336, 336)},
    ],
)
def test_image_metadata_only_rejects_encoder_inputs(extra, allow_missing_embeds):
    """Client-supplied encoder inputs must not make an item locally encodable."""
    ctx = build_model_context(_MODEL_ID, limit_mm_per_prompt={"image": 1})
    mm_config = ctx.model_config.multimodal_config
    mm_config.enable_mm_embeds = True
    mm_config.allow_missing_mm_embeddings = allow_missing_embeds
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    info = processor.info
    assert isinstance(info, Mllama4ProcessingInfo)
    item = {"aspect_ratios": [2, 3], **extra}
    if not allow_missing_embeds:
        rows = 7 * info.get_patch_per_chunk(info.get_hf_config().vision_config)
        item["image_embeds"] = torch.zeros(rows, ctx.model_config.get_hidden_size())
    with pytest.raises(ValueError, match="Unexpected image embedding fields"):
        info.parse_mm_data({"image": _get_embeds_data("image", [item], processor)})


def test_image_metadata_only_rejects_misshaped_embeds():
    """Packed embedding rows must match the total size of the tile grids."""
    ctx = build_model_context(_MODEL_ID, limit_mm_per_prompt={"image": 2})
    ctx.model_config.multimodal_config.enable_mm_embeds = True
    info = MULTIMODAL_REGISTRY.create_processor(ctx.model_config).info
    assert isinstance(info, Mllama4ProcessingInfo)
    num_rows = info.get_patch_per_chunk(info.get_hf_config().vision_config)
    hidden_size = ctx.model_config.get_hidden_size()
    packed = {
        "aspect_ratios": torch.tensor([[1, 1], [1, 1]]),
        "image_embeds": torch.zeros(2 * num_rows + 1, hidden_size),
    }
    with pytest.raises(ValueError, match="image_embeds must have shape"):
        info.parse_mm_data({"image": packed})


@pytest.mark.usefixtures("default_vllm_config")
def test_mm_device_do_normalize(image_assets: ImageTestAssets):
    """The flag is on by default, and device-side normalisation of the raw
    uint8 tiles must reproduce the tiles the HF processor normalises. HF
    rounds to bf16 before normalising, so the two can differ by one bf16 ulp
    in [-1, 1]."""
    device = current_platform.device_type
    ctx = build_model_context(_MODEL_ID, limit_mm_per_prompt={"image": 1})
    mm_config = ctx.model_config.multimodal_config
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    mm_items = processor.info.parse_mm_data({"image": image_assets[0].pil_image})

    outputs = processor("<|image|>", mm_items=mm_items)
    raw = outputs["mm_kwargs"].get_data()["pixel_values"]
    input_norm = build_mm_input_norm(ctx.model_config, layout="bchw").to(device)
    mm_config.mm_device_do_normalize = False
    outputs = processor("<|image|>", mm_items=mm_items)
    expected = outputs["mm_kwargs"].get_data()["pixel_values"]

    assert raw.dtype == torch.uint8
    torch.testing.assert_close(
        input_norm(raw.to(device), expected.dtype),
        expected.to(device),
        atol=2**-8,
        rtol=0,
    )
