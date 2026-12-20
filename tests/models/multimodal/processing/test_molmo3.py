# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Molmo3's multimodal preprocessing."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from PIL import Image

from vllm.model_executor.models.molmo3 import Molmo3VideoBackend
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.video import VideoSourceMetadata, VideoTargetMetadata

from ...utils import build_model_context

MODEL_ID = "allenai/Molmo3-4B"


@pytest.mark.parametrize("model_id", [MODEL_ID])
@pytest.mark.parametrize("max_crops", [1, 2])
@pytest.mark.parametrize("kwargs_on_init", [True, False])
def test_processor_override(
    model_id: str,
    max_crops: int,
    kwargs_on_init: bool,
):
    mm_processor_kwargs = {"max_crops": max_crops}
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=mm_processor_kwargs if kwargs_on_init else None,
        limit_mm_per_prompt={"image": 2},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    hf_processor_mm_kwargs = {} if kwargs_on_init else mm_processor_kwargs

    images = [Image.new("RGB", (1200, 900)), Image.new("RGB", (400, 300))]
    prompt = processor.dummy_inputs.get_dummy_text({"image": 2})

    processed = processor(
        prompt,
        mm_items=processor.info.parse_mm_data({"image": images}),
        hf_processor_mm_kwargs=hf_processor_mm_kwargs,
    )

    hf_processor = processor.info.get_hf_processor(**hf_processor_mm_kwargs)
    hf_processed = hf_processor(
        text=prompt,
        images=images,
        return_tensors="pt",
        **processor.info.ctx.get_merged_mm_kwargs(hf_processor_mm_kwargs),
    )
    assert processed["prompt_token_ids"] == hf_processed["input_ids"][0].tolist()

    for item in processed["mm_kwargs"]["image"]:
        assert item is not None
        pixels = item["pixel_values"].data
        assert isinstance(pixels, torch.Tensor)
        assert pixels.shape[0] <= max_crops + 1

    for placeholder in processed["mm_placeholders"]["image"]:
        # Transformers lets an image's layout and patch tokens attend to each
        # other as one block.
        assert placeholder.get_num_embeds() == placeholder.length
        assert len(placeholder.extract_embeds_range()) == 1


@pytest.mark.parametrize("model_id", [MODEL_ID])
def test_multi_image_cache(model_id: str):
    ctx = build_model_context(
        model_id,
        limit_mm_per_prompt={"image": 2},
        mm_processor_cache_gb=1,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    cache = MultiModalProcessorOnlyCache(ctx.model_config)

    img0 = Image.new("RGB", (512, 384), color="red")
    img1 = Image.new("RGB", (384, 512), color="blue")
    prompt = processor.dummy_inputs.get_dummy_text({"image": 2})

    uncached = processor(
        prompt,
        mm_items=processor.info.parse_mm_data({"image": [img0, img1]}),
    )
    processor(
        processor.dummy_inputs.get_dummy_text({"image": 1}),
        mm_items=processor.info.parse_mm_data({"image": [img0]}),
        cache=cache,
    )
    partial = processor(
        prompt,
        mm_items=processor.info.parse_mm_data({"image": [img0, img1]}),
        cache=cache,
    )
    assert partial["prompt_token_ids"] == uncached["prompt_token_ids"]
    for idx in (0, 1):
        actual_item = partial["mm_kwargs"]["image"][idx]
        expected_item = uncached["mm_kwargs"]["image"][idx]
        assert actual_item is not None and expected_item is not None
        actual_pos = actual_item["image_patch_pos_ids"].data
        expected_pos = expected_item["image_patch_pos_ids"].data
        assert isinstance(actual_pos, torch.Tensor)
        assert isinstance(expected_pos, torch.Tensor)
        torch.testing.assert_close(actual_pos, expected_pos)

    repeated = processor(
        prompt,
        mm_items=processor.info.parse_mm_data({"image": [img0, img0]}),
        cache=cache,
    )
    assert repeated["mm_hashes"]["image"][0] != repeated["mm_hashes"]["image"][1]
    for idx, expected_t in ((0, 0), (1, 2)):
        item = repeated["mm_kwargs"]["image"][idx]
        assert item is not None
        pos = item["image_patch_pos_ids"].data
        assert isinstance(pos, torch.Tensor)
        assert pos[0, :, 0].unique().tolist() == [expected_t]


@pytest.mark.parametrize("model_id", [MODEL_ID])
@pytest.mark.parametrize(
    "kwargs", [{}, {"num_frames": 4}, {"max_fps": 1.0}, {"do_sample_frames": False}]
)
def test_video_placeholders_follow_processor_sampling(
    model_id: str,
    kwargs: dict[str, object],
):
    ctx = build_model_context(
        model_id,
        limit_mm_per_prompt={"video": 1},
        mm_processor_cache_gb=1,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    frames = np.zeros((12, 224, 320, 3), dtype=np.uint8)
    metadata = {
        "fps": 4.0,
        "duration": 3.0,
        "total_num_frames": 12,
        "frames_indices": list(range(12)),
        "video_backend": "opencv",
        "do_sample_frames": True,
    }
    prompt = "<|video|>"
    hf_processor = processor.info.get_hf_processor()
    reference = hf_processor(
        text=prompt,
        videos=[frames],
        video_metadata=[{k: v for k, v in metadata.items() if k != "do_sample_frames"}],
        return_tensors="pt",
        **({"do_sample_frames": True} | kwargs),
    )
    expected_ids = reference["input_ids"][0].tolist()

    cache = MultiModalProcessorOnlyCache(ctx.model_config)
    for _ in range(2):
        processed = processor(
            prompt,
            mm_items=processor.info.parse_mm_data(
                {"video": [(frames, deepcopy(metadata))]}
            ),
            hf_processor_mm_kwargs=kwargs,
            cache=cache,
        )
        assert processed["prompt_token_ids"] == expected_ids
        data = processed["mm_kwargs"].get_data()
        num_pooled = data["video_num_pooled_patches"]
        num_frames = int(data["video_num_crops"].sum())
        assert isinstance(num_pooled, torch.Tensor)
        placeholder = processed["mm_placeholders"]["video"][0]
        # <frame_start> and <frame_end> are vision tokens too. Timestamp text
        # splits the rest into one run per frame, plus <frame_start> alone.
        assert placeholder.get_num_embeds() == int(num_pooled.sum()) + 2
        assert len(placeholder.extract_embeds_range()) == num_frames + 1


@pytest.mark.parametrize(
    ("total_frames", "duration", "expected_len"),
    [
        (300, 10.0, 20),
        (3000, 100.0, 128),
    ],
)
def test_video_backend_sampling(
    total_frames: int,
    duration: float,
    expected_len: int,
):
    indices = Molmo3VideoBackend.compute_frames_index_to_sample(
        VideoSourceMetadata(
            total_frames_num=total_frames, original_fps=30.0, duration=duration
        ),
        VideoTargetMetadata(num_frames=-1, fps=-1, max_duration=-1),
    )
    assert len(indices) == expected_len
    assert indices[0] == 0
    assert indices[-1] < total_frames
