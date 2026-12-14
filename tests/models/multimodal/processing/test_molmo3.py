# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import deepcopy

import numpy as np
import pytest
import torch
from PIL import Image

from vllm.config.multimodal import MultiModalDummyOptions, VideoDummyOptions
from vllm.model_executor.models.molmo3 import Molmo3VideoBackend, _build_image_tokens
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.video import VideoSourceMetadata, VideoTargetMetadata

from ...utils import build_model_context

MODEL_NAME = "allenai/Molmo3-4B"

pytestmark = pytest.mark.skip_global_cleanup


def _make_processor(**kwargs):
    ctx = build_model_context(MODEL_NAME, **kwargs)
    return ctx, MULTIMODAL_REGISTRY.create_processor(ctx.model_config)


def _get_tensor(item, key: str) -> torch.Tensor:
    assert item is not None
    val = item[key].data
    assert isinstance(val, torch.Tensor)
    return val


def test_molmo3_video_backend_sampling():
    """Molmo3VideoBackend samples at max_fps for short videos and evenly for long."""
    target = VideoTargetMetadata(num_frames=-1, fps=-1, max_duration=-1)

    short = Molmo3VideoBackend.compute_frames_index_to_sample(
        VideoSourceMetadata(total_frames_num=300, original_fps=30.0, duration=10.0),
        target,
    )
    assert len(short) == 20 and (short[0], short[1], short[-1]) == (0, 15, 285)

    long = Molmo3VideoBackend.compute_frames_index_to_sample(
        VideoSourceMetadata(total_frames_num=3000, original_fps=30.0, duration=100.0),
        target,
    )
    assert len(long) == 128 and long[0] == 0 and long[-1] < 3000


@pytest.mark.usefixtures("default_vllm_config")
def test_multi_image_t_continuity_and_partial_cache_hit():
    """Multi-image prompts advance patch `t` by +2 per image across cache states."""
    ctx, processor = _make_processor(
        limit_mm_per_prompt={"image": 3}, mm_processor_cache_gb=0.05
    )
    img0 = Image.new("RGB", (512, 384), color="red")
    img1 = Image.new("RGB", (384, 512), color="blue")
    prompt2 = processor.dummy_inputs.get_dummy_text({"image": 2})

    uncached = processor(
        prompt2, mm_items=processor.info.parse_mm_data({"image": [img0, img1]})
    )
    pos0 = _get_tensor(uncached["mm_kwargs"]["image"][0], "image_patch_pos_ids")
    pos1 = _get_tensor(uncached["mm_kwargs"]["image"][1], "image_patch_pos_ids")
    assert pos0[0, :, 0].unique().tolist() == [0]
    assert set(pos0[1:, :, 0].unique().tolist()) <= {0, 1}
    assert 1 in pos0[1:, :, 0].unique().tolist()
    assert pos1[0, :, 0].unique().tolist() == [2]
    assert 3 in pos1[1:, :, 0].unique().tolist()

    for ph, item in zip(
        uncached["mm_placeholders"]["image"], uncached["mm_kwargs"]["image"]
    ):
        low_h, low_w, high_h, high_w = _get_tensor(item, "image_grids").tolist()
        assert ph.get_num_embeds() == low_h * low_w + high_h * high_w
        assert len(ph.extract_embeds_range()) == 1 + high_h

    # Pre-warm cache with img0 alone, then process [img0, img1] (partial cache hit).
    cache = MultiModalProcessorOnlyCache(ctx.model_config)
    processor(
        processor.dummy_inputs.get_dummy_text({"image": 1}),
        mm_items=processor.info.parse_mm_data({"image": [img0]}),
        cache=cache,
    )
    partial = processor(
        prompt2,
        mm_items=processor.info.parse_mm_data({"image": [img0, img1]}),
        cache=cache,
    )
    assert partial["prompt_token_ids"] == uncached["prompt_token_ids"]
    for idx in (0, 1):
        torch.testing.assert_close(
            _get_tensor(partial["mm_kwargs"]["image"][idx], "image_patch_pos_ids"),
            _get_tensor(uncached["mm_kwargs"]["image"][idx], "image_patch_pos_ids"),
        )

    # Repeated identical image must get distinct hashes so `t` stays distinct.
    rep = processor(
        prompt2,
        mm_items=processor.info.parse_mm_data({"image": [img0, img0]}),
        cache=cache,
    )
    assert rep["mm_hashes"]["image"][0] != rep["mm_hashes"]["image"][1]
    for idx, expected_t in ((0, 0), (1, 2)):
        pos = _get_tensor(rep["mm_kwargs"]["image"][idx], "image_patch_pos_ids")
        assert pos[0, :, 0].unique().tolist() == [expected_t]


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("max_crops", [1, 2])
def test_crop_kwargs_match_processed_image_tokens(max_crops: int):
    """`max_crops` overrides work both on engine init and per request."""
    images = [Image.new("RGB", (1200, 900)), Image.new("RGB", (400, 300))]
    kwargs = {"max_crops": max_crops}
    results = []
    for on_engine in (False, True):
        _, processor = _make_processor(
            mm_processor_kwargs=kwargs if on_engine else None,
            limit_mm_per_prompt={"image": 2},
            mm_processor_cache_gb=0.01,
        )
        result = processor(
            processor.dummy_inputs.get_dummy_text({"image": 2}),
            mm_items=processor.info.parse_mm_data({"image": images}),
            hf_processor_mm_kwargs={} if on_engine else kwargs,
        )
        hf_config = processor.info.get_hf_config()
        for ph, item in zip(
            result["mm_placeholders"]["image"], result["mm_kwargs"]["image"]
        ):
            expected = _build_image_tokens(
                _get_tensor(item, "image_grids").tolist(), hf_config
            )
            assert ph.length == len(expected)
            assert (
                result["prompt_token_ids"][ph.offset : ph.offset + ph.length]
                == expected
            )
            assert _get_tensor(item, "pixel_values").shape[0] <= max_crops + 1
        results.append(result["prompt_token_ids"])
    assert results[0] == results[1]


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    "kwargs", [{}, {"num_frames": 4}, {"max_fps": 1.0}, {"do_sample_frames": False}]
)
def test_video_placeholders_and_prefix_ranges_match_hf_processor(kwargs: dict):
    """Video prompt tokens, timestamps, and per-frame prefix ranges match HF."""
    ctx, processor = _make_processor(
        limit_mm_per_prompt={"video": 1}, mm_processor_cache_gb=0.05
    )
    frames = np.zeros((12, 224, 320, 3), dtype=np.uint8)
    metadata = {
        "fps": 4.0,
        "duration": 3.0,
        "total_num_frames": 12,
        "frames_indices": list(range(12)),
        "video_backend": "opencv",
        "do_sample_frames": True,
    }
    hf_processor = processor.info.get_hf_processor()
    reference = hf_processor(
        text="<|video|>",
        videos=[frames],
        video_metadata=[{k: v for k, v in metadata.items() if k != "do_sample_frames"}],
        return_tensors="pt",
        **({"do_sample_frames": True} | kwargs),
    )
    expected_ids = reference["input_ids"][0].tolist()

    cache = MultiModalProcessorOnlyCache(ctx.model_config)
    for _ in range(2):
        processed = processor(
            "<|video|>",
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
        ph = processed["mm_placeholders"]["video"][0]
        assert ph.get_num_embeds() == int(num_pooled.sum())
        # One contiguous visual-feature span per frame.
        assert len(ph.extract_embeds_range()) == num_frames
        assert data["video_patch_pos_ids"][:, 0, 0].tolist() == list(range(num_frames))


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    ("num_frames_override", "expected_frames"), [(1, 2), (2, 2), (3, 3)]
)
def test_dummy_video_num_frames_override_honors_min_of_two(
    num_frames_override: int, expected_frames: int
):
    _, processor = _make_processor(
        limit_mm_per_prompt={"video": 1}, mm_processor_cache_gb=0
    )
    data = processor.dummy_inputs.get_dummy_mm_data(
        seq_len=4096,
        mm_counts={"image": 0, "video": 1},
        mm_options=MultiModalDummyOptions(
            video=VideoDummyOptions(num_frames=num_frames_override)
        ),
    )
    videos = data["video"]
    assert isinstance(videos, list) and len(videos) == 1
    assert isinstance(videos[0], tuple) and videos[0][0].shape[0] == expected_frames
