# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import transformers
from packaging.version import Version

from vllm.assets.video import VideoAsset
from vllm.model_executor.models.glm4_1v import (
    Glm4vForConditionalGeneration,
    Glm4vProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.inputs import batched_tensors_equal
from vllm.multimodal.video import DynamicVideoBackend, VideoBackend

from ...utils import build_model_context


@pytest.mark.parametrize(
    (
        "max_video_pixels",
        "max_tokens",
        "expected_num_frames",
        "expected_num_frames_legacy",
    ),
    [
        (47_040_000, 124_988, 23, 11),
        (47_040_000, 30_000, 23, 24),
        (100_352_000, 124_988, 79, 21),
        (100_352_000, 30_000, 7, 7),
        (100_352_000, 0, 1, 1),
    ],
)
def test_get_max_video_frames_matches_glm_resize(
    max_video_pixels: int,
    max_tokens: int,
    expected_num_frames: int,
    expected_num_frames_legacy: int,
):
    # transformers#51155 counts the frames padded to `temporal_patch_size`
    # in the pixel budget of `smart_resize`, which changes the result for odd
    # frame counts.
    if Version(transformers.__version__) < Version("5.26.0"):
        expected_num_frames = expected_num_frames_legacy

    info = Mock(spec=Glm4vProcessingInfo)
    info.get_image_size_with_most_features.return_value = (2184, 2184)
    info._get_video_max_pixels.return_value = max_video_pixels
    vision_config = info.get_hf_config.return_value.vision_config
    vision_config.patch_size = 14
    vision_config.spatial_merge_size = 2
    vision_config.temporal_patch_size = 2
    info._get_vision_info.side_effect = lambda **kwargs: (
        Glm4vProcessingInfo._get_vision_info(info, **kwargs)
    )

    num_frames = Glm4vProcessingInfo._get_max_video_frames(
        info,
        max_tokens=max_tokens,
    )

    assert num_frames == expected_num_frames
    assert info._get_video_max_pixels.call_count == 1
    assert info._get_vision_info.call_count == 600


def test_encoder_cudagraph_uses_model_video_frame_limit():
    model = Mock()

    assert Glm4vForConditionalGeneration.get_max_frames_per_video(model) == 600


@pytest.mark.parametrize(
    ("temporal_patch_size", "expected_grid_t"),
    [(2, 9), (4, 5), (8, 3)],
)
def test_vision_info_rounds_up_temporal_frames(
    temporal_patch_size: int,
    expected_grid_t: int,
):
    info = Mock(spec=Glm4vProcessingInfo)
    vision_config = info.get_hf_config.return_value.vision_config
    vision_config.patch_size = 14
    vision_config.spatial_merge_size = 2
    vision_config.temporal_patch_size = temporal_patch_size

    _, num_vision_tokens = Glm4vProcessingInfo._get_vision_info(
        info,
        image_width=28,
        image_height=28,
        num_frames=17,
        do_resize=False,
    )

    assert num_vision_tokens == expected_grid_t


@pytest.mark.parametrize("model_id", ["zai-org/GLM-4.1V-9B-Thinking"])
@pytest.mark.parametrize("expected_toks_per_frame", [299])
@pytest.mark.parametrize(
    "num_frames, fps, expected_grid_t",
    [
        # pre-sampled fixed frames (unexpected behavior,
        # but we still expect it to work without errors)
        (32, 1, 16),
        (32, 2, 16),
        (128, 1, 64),
        (128, 2, 64),
        # post-sampled frames (expected behavior)
        (-1, 1, 5),
        (-1, 2, 10),
    ],
)
def test_processor_override(
    model_id: str,
    expected_toks_per_frame: int,
    expected_grid_t: int,
    fps: int,
    num_frames: int,
):
    """Ensure GLM4vMultiModalProcessor can handle video frames properly."""
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=None,
        limit_mm_per_prompt={"video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    hf_processor_mm_kwargs = {"fps": fps}

    # Build the image str / prompt based on the number of images we pass
    video_assets = VideoAsset(name="baby_reading", num_frames=num_frames)
    prompt = "<|begin_of_video|><|video|><|end_of_video|>"

    video, metadata = video_assets.np_ndarrays, video_assets.metadata
    metadata["fps"] = fps
    mm_data = {"video": [(video, metadata)]}

    processed_inputs = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs=hf_processor_mm_kwargs,
    )

    # Ensure we have the right number of placeholders per num_crops size
    hf_processor = processor.info.get_hf_processor(**hf_processor_mm_kwargs)
    image_token_id = hf_processor.image_token_id
    video_tok_count = processed_inputs["prompt_token_ids"].count(image_token_id)
    grid_t, _, _ = processed_inputs["mm_kwargs"].get_data()["video_grid_thw"][0]

    assert grid_t == expected_grid_t
    assert video_tok_count == expected_toks_per_frame * grid_t


@pytest.mark.parametrize("model_id", ["zai-org/GLM-4.1V-9B-Thinking"])
@pytest.mark.parametrize("fps", [2])
@pytest.mark.parametrize("backend", ["opencv"])
def test_video_loader_consistency(
    model_id: str,
    fps: int,
    backend: str,
):
    """Ensure dynamic video loader (pre-sampled by loader) and normal video
    loader (post-sampled by processor) produce same video processing outputs.
    """
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=None,
        limit_mm_per_prompt={"video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    hf_processor_mm_kwargs = {"fps": fps}

    # Build the image str / prompt based on the number of images we pass
    prompt = "<|begin_of_video|><|video|><|end_of_video|>"

    video_path = VideoAsset(name="baby_reading", num_frames=-1).video_path
    with open(video_path, "rb") as f:
        video_bytes = f.read()

    static_video, static_metadata = VideoBackend.load_bytes(
        video_bytes, backend=backend
    )
    dynamic_video, dynamic_metadata = DynamicVideoBackend.load_bytes(
        video_bytes, fps=fps, backend=backend
    )

    # pre-sampled loader shouldn't read all frames
    assert len(dynamic_video) < len(static_video)

    static_mm_data = {"video": [(static_video, static_metadata)]}
    dynamic_mm_data = {"video": [(dynamic_video, dynamic_metadata)]}

    static_outputs = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(static_mm_data),
        hf_processor_mm_kwargs=hf_processor_mm_kwargs,
    )
    dynamic_outputs = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(dynamic_mm_data),
        hf_processor_mm_kwargs=hf_processor_mm_kwargs,
    )

    assert static_outputs["prompt_token_ids"] == dynamic_outputs["prompt_token_ids"]
    assert batched_tensors_equal(
        static_outputs["mm_kwargs"].get_data(),
        dynamic_outputs["mm_kwargs"].get_data(),
    )


# Far above any stock GLM-4.1V pixel budget, so an override is unmistakable.
_SCOPED_MAX_PIXELS = 469762048


def _probe_max_pixels(
    model_id: str, mm_processor_kwargs: dict | None
) -> tuple[int, int]:
    """Return the (video, image) pixel budgets vLLM computes."""
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={"image": 1, "video": 1},
    )
    info = MULTIMODAL_REGISTRY.create_processor(ctx.model_config).info
    assert isinstance(info, Glm4vProcessingInfo)
    return info._get_video_max_pixels(), info._get_image_max_pixels()


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("model_id", ["zai-org/GLM-4.1V-9B-Thinking"])
def test_videos_kwargs_max_pixels_does_not_leak_into_image_budget(model_id: str):
    """A scoped `videos_kwargs` override must reach only the video budget.

    The HF processor already honors the nested dict, so when vLLM's own
    budget reads ignore it the two disagree about how many tokens a video
    expands to.
    """
    stock_video, stock_image = _probe_max_pixels(model_id, None)
    assert stock_video != _SCOPED_MAX_PIXELS
    assert stock_image != _SCOPED_MAX_PIXELS

    scoped_video, scoped_image = _probe_max_pixels(
        model_id, {"videos_kwargs": {"max_pixels": _SCOPED_MAX_PIXELS}}
    )
    assert scoped_video == _SCOPED_MAX_PIXELS
    assert scoped_image == stock_image

    # A flat override keeps the previous shared-namespace behavior.
    flat_video, flat_image = _probe_max_pixels(
        model_id, {"max_pixels": _SCOPED_MAX_PIXELS}
    )
    assert flat_video == _SCOPED_MAX_PIXELS
    assert flat_image == _SCOPED_MAX_PIXELS


# Well below the stock GLM-4.1V image budget, so a scoped override is visible.
_SMALL_MAX_PIXELS = 1_003_520


def _get_info(model_id: str, mm_processor_kwargs: dict | None):
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={"image": 1, "video": 1},
    )
    return MULTIMODAL_REGISTRY.create_processor(ctx.model_config).info


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("model_id", ["zai-org/GLM-4.1V-9B-Thinking"])
def test_size_bound_follows_the_modality_being_sized(model_id: str):
    """`get_image_size_with_most_features` reads the scope it is sized for.

    An `images_kwargs` override must move the image bound, and must not
    move the bound used for video tokens and the dummy video.
    """
    stock = _get_info(model_id, None)
    scoped = _get_info(model_id, {"images_kwargs": {"max_pixels": _SMALL_MAX_PIXELS}})

    stock_width, stock_height = stock.get_image_size_with_most_features()
    width, height = scoped.get_image_size_with_most_features()
    assert width * height <= _SMALL_MAX_PIXELS < stock_width * stock_height

    assert scoped.get_image_size_with_most_features(
        modality="video"
    ) == stock.get_image_size_with_most_features(modality="video")
    assert scoped._get_max_video_frames(30_000) == stock._get_max_video_frames(30_000)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"fps": 1.0},
        {"do_sample_frames": False},
        {"fps": 1.0, "return_metadata": False},
        {"videos_kwargs": {"fps": 1.0, "return_metadata": True}},
        {"videos_kwargs": {"fps": 1.0, "return_metadata": False}},
    ],
)
@pytest.mark.parametrize("kwargs_on_init", [False, True])
@pytest.mark.parametrize("token_prompt", [False, True])
def test_video_timestamps_follow_processor_sampling(
    kwargs,
    kwargs_on_init,
    token_prompt,
):
    """Prompt timestamps must describe the frames HF actually sampled."""
    ctx = build_model_context(
        "zai-org/GLM-4.1V-9B-Thinking",
        limit_mm_per_prompt={"video": 1},
        mm_processor_cache_gb=1,
        mm_processor_kwargs=kwargs if kwargs_on_init else None,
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
    prompt = "<|begin_of_video|><|video|><|end_of_video|>"
    hf_processor = processor.info.get_hf_processor()
    reference_kwargs = dict(kwargs)
    reference_kwargs.update(reference_kwargs.pop("videos_kwargs", {}))
    reference_kwargs["return_metadata"] = True
    reference = hf_processor(
        text=prompt,
        videos=[frames],
        video_metadata=[{k: v for k, v in metadata.items() if k != "do_sample_frames"}],
        return_tensors="pt",
        **({"do_sample_frames": True} | reference_kwargs),
    )
    if token_prompt:
        prompt = ctx.tokenizer.encode(prompt)
    cache = MultiModalProcessorOnlyCache(ctx.model_config)
    for _ in range(2):
        mm_data = {"video": [(frames, deepcopy(metadata))]}
        processed = processor(
            prompt,
            mm_items=processor.info.parse_mm_data(mm_data),
            hf_processor_mm_kwargs={} if kwargs_on_init else kwargs,
            cache=cache,
        )
        data = processed["mm_kwargs"].get_data()
        assert torch.equal(data["video_grid_thw"], reference["video_grid_thw"])
        assert processed["prompt_token_ids"] == reference["input_ids"][0].tolist()
        assert mm_data["video"][0][1] == metadata
