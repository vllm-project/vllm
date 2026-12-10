# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import numpy as np
import pytest
import torch
from PIL import Image

from vllm.assets.video import VideoAsset
from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY

from ....conftest import ImageTestAssets
from ...utils import build_model_context

MODEL_ID = "nvidia/Cosmos3-Edge"
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"
LOCAL_MODEL_PATH = os.getenv("COSMOS3_EDGE_MODEL_PATH")


@pytest.fixture(scope="module")
def processor():
    if LOCAL_MODEL_PATH:
        model_config = ModelConfig(
            LOCAL_MODEL_PATH,
            tokenizer=LOCAL_MODEL_PATH,
            max_model_len=4096,
            limit_mm_per_prompt={"image": 2, "video": 1},
        )
    else:
        ctx = build_model_context(
            MODEL_ID,
            limit_mm_per_prompt={"image": 2, "video": 1},
        )
        model_config = ctx.model_config

    return MULTIMODAL_REGISTRY.create_processor(model_config)


def _assert_image_outputs(processor, processed, num_images: int) -> None:
    mm_data = processed["mm_kwargs"].get_data()
    grid_thw = mm_data["image_grid_thw"]
    pixel_values = mm_data["pixel_values"]

    assert grid_thw.shape == (num_images, 3)
    assert pixel_values.shape[0] == int(grid_thw.prod(dim=-1).sum())

    merge_size = processor.info.get_hf_config().vision_config.spatial_merge_size
    expected_tokens = (grid_thw.prod(dim=-1) // merge_size**2).tolist()
    image_placeholders = processed["mm_placeholders"]["image"]

    assert len(image_placeholders) == num_images
    assert [placeholder.length for placeholder in image_placeholders] == (
        expected_tokens
    )

    image_token_id = processor.info.get_hf_processor().image_token_id
    assert processed["prompt_token_ids"].count(image_token_id) == sum(expected_tokens)


def _assert_video_outputs(processor, processed) -> None:
    mm_data = processed["mm_kwargs"].get_data()
    grid_thw = mm_data["video_grid_thw"]
    pixel_values = mm_data["pixel_values_videos"]

    assert grid_thw.shape == (1, 3)
    assert pixel_values.shape[0] == int(grid_thw.prod())
    assert len(processed["mm_placeholders"]["video"]) == 1

    merge_size = processor.info.get_hf_config().vision_config.spatial_merge_size
    expected_tokens = int(grid_thw.prod()) // merge_size**2
    video_token_id = processor.info.get_hf_config().video_token_id
    prompt_token_ids = processed["prompt_token_ids"]
    assert prompt_token_ids.count(video_token_id) == expected_tokens

    hf_processor = processor.info.get_hf_processor()
    expected_frame_wrappers = int(grid_thw[:, 0].sum())
    assert (
        prompt_token_ids.count(hf_processor.vision_start_token_id)
        == expected_frame_wrappers
    )
    assert (
        prompt_token_ids.count(hf_processor.vision_end_token_id)
        == expected_frame_wrappers
    )


@pytest.mark.parametrize("num_images", [1, 2])
def test_process_images(
    processor,
    image_assets: ImageTestAssets,
    num_images: int,
) -> None:
    images = [asset.pil_image for asset in image_assets[:num_images]]
    processed = processor(
        IMAGE_PLACEHOLDER * num_images,
        mm_items=processor.info.parse_mm_data({"image": images}),
        hf_processor_mm_kwargs={},
    )

    _assert_image_outputs(processor, processed, num_images)


def test_process_video(processor) -> None:
    video_asset = VideoAsset(name="baby_reading", num_frames=8)
    video = (video_asset.np_ndarrays, video_asset.metadata)
    processed = processor(
        VIDEO_PLACEHOLDER,
        mm_items=processor.info.parse_mm_data({"video": [video]}),
        hf_processor_mm_kwargs={},
    )

    _assert_video_outputs(processor, processed)


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    ("model_id", "with_video"), [(MODEL_ID, True), ("nvidia/Alpamayo2-Edge", False)]
)
def test_mm_device_do_normalize(model_id: str, with_video: bool) -> None:
    """Raw pixels normalised on device must match the CPU processor output."""
    from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm

    limits = {"image": 1, "video": 1} if with_video else {"image": 1}
    ctx = build_model_context(model_id, limit_mm_per_prompt=limits)
    assert ctx.model_config.multimodal_config.mm_device_do_normalize
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    rng = np.random.RandomState(0)
    mm_data = {
        "image": [Image.fromarray(rng.randint(0, 256, (470, 310, 3), dtype=np.uint8))]
    }
    prompt = IMAGE_PLACEHOLDER
    if with_video:
        video_asset = VideoAsset(name="baby_reading", num_frames=8)
        mm_data["video"] = [(video_asset.np_ndarrays, video_asset.metadata)]
        prompt += VIDEO_PLACEHOLDER
    # Distinct per-channel stats, so a wrong channel layout cannot pass.
    mean, std = [0.1, 0.5, 0.9], [0.2, 0.4, 0.8]

    def run(device_normalize: bool) -> dict[str, torch.Tensor]:
        ctx.model_config.multimodal_config.mm_device_do_normalize = device_normalize
        out = processor(
            prompt,
            mm_items=processor.info.parse_mm_data(mm_data),
            hf_processor_mm_kwargs={"image_mean": mean, "image_std": std},
        )
        return out["mm_kwargs"].get_data()

    normalized = run(False)
    raw = run(True)
    input_norm = FusedMMInputNorm(mean, std, 1 / 255)

    keys = ["pixel_values", "pixel_values_videos"] if with_video else ["pixel_values"]
    for key in keys:
        assert raw[key].dtype == torch.uint8
        # Patches are channel-last, as in Cosmos3EdgeVisionModel.forward.
        torch.testing.assert_close(
            input_norm.forward_native(
                raw[key].reshape(-1, 3), normalized[key].dtype
            ).view(raw[key].shape),
            normalized[key],
            rtol=1e-5,
            atol=1e-5,
        )
