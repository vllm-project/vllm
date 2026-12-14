# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark accepts images that the caller already ran through
`preprocess_image`, and processes them exactly like raw images."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from vllm.config.multimodal import MultiModalConfig
from vllm.models.muse_spark.common.processor import (
    MuseSparkOmniMultiModalDataParser,
    MuseSparkOmniMultiModalProcessor,
    MuseSparkOmniProcessingInfo,
    PreprocessConfig,
    preprocess_image,
)
from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.image import convert_image_mode, normalize_image
from vllm.multimodal.inputs import MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems


class _ImageTokenizer:
    _VOCAB = {
        "<|image_start|>": 100,
        "<|image_end|>": 101,
        "<|patch|>": 102,
    }

    def get_vocab(self) -> dict[str, int]:
        return self._VOCAB

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        return [self._VOCAB[text]]


def _images() -> list[Image.Image]:
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)
    rgba = rng.integers(0, 256, size=(80, 64, 4), dtype=np.uint8)
    return [Image.fromarray(rgb), Image.fromarray(rgba, "RGBA")]


def _processor(enable_mm_embeds: bool) -> MuseSparkOmniMultiModalProcessor:
    """The image path of the processor, without a checkpoint."""
    mm_config = MultiModalConfig(enable_mm_embeds=enable_mm_embeds)
    model_config = SimpleNamespace(
        multimodal_config=mm_config,
        get_multimodal_config=lambda: mm_config,
        get_inputs_embeds_size=lambda: None,
    )
    tokenizer = _ImageTokenizer()
    info = MuseSparkOmniProcessingInfo.__new__(MuseSparkOmniProcessingInfo)
    info.__dict__["processor_config"] = {}
    info.__dict__["preprocess_config"] = PreprocessConfig()
    info.ctx = SimpleNamespace(
        model_config=model_config,
        get_mm_config=lambda: mm_config,
        get_tokenizer=lambda: tokenizer,
    )
    info.get_supported_mm_limits = lambda: {"image": None, "video": None}
    processor = MuseSparkOmniMultiModalProcessor.__new__(
        MuseSparkOmniMultiModalProcessor
    )
    processor.info = info
    return processor


def _run_image_path(
    processor: MuseSparkOmniMultiModalProcessor, mm_data: dict, validate: bool
) -> tuple[MultiModalDataItems, MultiModalKwargsItems]:
    mm_items = processor.info.parse_mm_data(mm_data, validate=validate)
    hf_inputs = processor._apply_hf_processor_main(mm_items, {})
    fields = processor._get_mm_fields_config(hf_inputs, {})
    return mm_items, MultiModalKwargsItems.from_hf_inputs(hf_inputs, fields)


@pytest.mark.parametrize("patch_counts_as_tensor", [False, True])
def test_preprocessed_images_match_raw_images(patch_counts_as_tensor: bool) -> None:
    processor = _processor(enable_mm_embeds=True)
    assert isinstance(processor.info.data_parser, MuseSparkOmniMultiModalDataParser)

    images = _images()
    expected_items, expected = _run_image_path(
        processor, {"image": images}, validate=False
    )

    # What a caller does ahead of time, e.g. on a thread pool.
    config = processor._get_preprocess_config()
    preprocessed = [
        preprocess_image(convert_image_mode(normalize_image(image), "RGB"), config)
        for image in images
    ]
    patch_counts: list[int] | torch.Tensor = [n_tokens for _, n_tokens in preprocessed]
    if patch_counts_as_tensor:
        patch_counts = torch.tensor(patch_counts, dtype=torch.int64)

    mm_data = {
        "image": {
            "images": [tensor for tensor, _ in preprocessed],
            "image_patch_counts": patch_counts,
        }
    }
    actual_items, actual = _run_image_path(processor, mm_data, validate=True)

    assert len(actual["image"]) == len(expected["image"]) == len(images)
    for actual_item, expected_item in zip(actual["image"], expected["image"]):
        assert actual_item.keys() == expected_item.keys()
        for key in expected_item:
            assert actual_item[key].field == expected_item[key].field
        assert torch.equal(actual_item["images"].data, expected_item["images"].data)
        actual_count = actual_item["image_patch_counts"].data
        if isinstance(actual_count, torch.Tensor):
            actual_count = actual_count.item()
        assert actual_count == expected_item["image_patch_counts"].data

    # Placeholder expansion must match raw images for both list and tensor counts.
    expected_updates = processor._get_prompt_updates(expected_items, {}, expected)
    actual_updates = processor._get_prompt_updates(actual_items, {}, actual)
    assert len(actual_updates) == len(expected_updates) == 1
    exp_content = expected_updates[0].content
    act_content = actual_updates[0].content
    assert callable(exp_content) and callable(act_content)
    for i in range(len(images)):
        exp_details = exp_content(i)
        act_details = act_content(i)
        assert act_details.full == exp_details.full
        assert callable(act_details.is_embed) and callable(exp_details.is_embed)
        assert torch.equal(
            act_details.is_embed(act_details.full),
            exp_details.is_embed(exp_details.full),
        )

    # Batched model kwargs ("images") must also match.
    expected_data = expected.get_data()
    actual_data = actual.get_data()
    assert len(actual_data["images"]) == len(expected_data["images"]) == len(images)
    for act_img, exp_img in zip(actual_data["images"], expected_data["images"]):
        assert torch.equal(act_img, exp_img)

    # Content hashing (when callers omit multi_modal_uuids) must work cleanly.
    hashes = [
        MultiModalHasher.hash_kwargs(
            "blake3", image=actual_items["image"].get_item_for_hash(i)
        )
        for i in range(len(images))
    ]
    assert len(set(hashes)) == len(images)


def test_numpy_images_match_pil_images() -> None:
    """NumPy image inputs still route through the raw image parser (#69099)."""
    processor = _processor(enable_mm_embeds=True)
    rng = np.random.default_rng(1)
    arrays = [
        rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(64, 80, 3), dtype=np.uint8),
    ]
    pil_images = [Image.fromarray(arr) for arr in arrays]

    _, expected = _run_image_path(processor, {"image": pil_images}, validate=True)
    _, actual_list = _run_image_path(processor, {"image": arrays}, validate=True)
    _, actual_single = _run_image_path(processor, {"image": arrays[0]}, validate=True)

    assert len(actual_list["image"]) == len(expected["image"]) == len(arrays)
    for actual_item, expected_item in zip(actual_list["image"], expected["image"]):
        assert torch.equal(actual_item["images"].data, expected_item["images"].data)
        assert (
            actual_item["image_patch_counts"].data
            == expected_item["image_patch_counts"].data
        )
    assert len(actual_single["image"]) == 1
    assert torch.equal(
        actual_single["image"][0]["images"].data, expected["image"][0]["images"].data
    )


def test_preprocessed_images_need_enable_mm_embeds() -> None:
    processor = _processor(enable_mm_embeds=False)
    mm_data = {
        "image": {
            "images": [torch.zeros(3, 28, 28)],
            "image_patch_counts": [1],
        }
    }

    with pytest.raises(ValueError, match="enable-mm-embeds"):
        processor.info.parse_mm_data(mm_data)


def test_preprocessed_images_need_patch_counts() -> None:
    processor = _processor(enable_mm_embeds=True)

    with pytest.raises(ValueError, match="image_patch_counts"):
        processor.info.parse_mm_data({"image": {"images": [torch.zeros(3, 28, 28)]}})


def test_preprocessed_images_reject_mismatched_lengths() -> None:
    processor = _processor(enable_mm_embeds=True)
    mm_data = {
        "image": {
            "images": [torch.zeros(3, 28, 28), torch.zeros(3, 28, 28)],
            "image_patch_counts": [1],
        }
    }

    with pytest.raises(ValueError, match="batch sizes"):
        processor.info.parse_mm_data(mm_data)
