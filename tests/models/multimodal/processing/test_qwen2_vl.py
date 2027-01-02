# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor

from vllm.config import ModelConfig, SchedulerConfig, VllmConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.models.qwen2_vl import Qwen2VLProcessingInfo
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.inputs import batched_tensors_equal
from vllm.multimodal.processing.context import InputProcessingContext
from vllm.platforms import current_platform
from vllm.v1.core.encoder_cache_manager import compute_mm_encoder_budget

from ....conftest import ImageTestAssets
from ...utils import build_model_context


@pytest.mark.parametrize(
    ("mm_kwargs", "expected"),
    [
        (
            {"size": {"shortest_edge": 64, "longest_edge": 1024}},
            {
                "size": {"shortest_edge": 64, "longest_edge": 1024},
                "min_pixels": 64,
                "max_pixels": 1024,
            },
        ),
        (
            {"min_pixels": 64, "max_pixels": 1024},
            {
                "min_pixels": 64,
                "max_pixels": 1024,
                "size": {"shortest_edge": 64, "longest_edge": 1024},
            },
        ),
        (
            {
                "size": {"shortest_edge": 64, "longest_edge": 1024},
                "min_pixels": 128,
                "max_pixels": 2048,
            },
            {
                "size": {"shortest_edge": 64, "longest_edge": 1024},
                "min_pixels": 128,
                "max_pixels": 2048,
            },
        ),
        (
            {
                "min_pixels": None,
                "size": {"shortest_edge": 0},
                "images_kwargs": {"max_pixels": 4096},
                "videos_kwargs": {"size": {"longest_edge": 8192}},
            },
            {
                "min_pixels": None,
                "size": {"shortest_edge": 0},
                "images_kwargs": {
                    "max_pixels": 4096,
                    "size": {"longest_edge": 4096},
                },
                "videos_kwargs": {
                    "size": {"longest_edge": 8192},
                    "max_pixels": 8192,
                },
            },
        ),
        (
            {"min_pixels": 0},
            {"min_pixels": 0, "size": {"shortest_edge": 0}},
        ),
        (
            {"size": None, "min_pixels": 64},
            {"size": {"shortest_edge": 64}, "min_pixels": 64},
        ),
    ],
)
def test_complete_mm_processor_size_aliases(
    mm_kwargs: dict[str, object],
    expected: dict[str, object],
) -> None:
    original = deepcopy(mm_kwargs)

    actual = Qwen2VLProcessingInfo._complete_mm_processor_size_aliases(mm_kwargs)

    assert actual == expected
    assert mm_kwargs == original


def test_merge_and_resolve_mm_processor_kwargs_preserves_request_alias_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mm_config = MultiModalConfig(
        mm_processor_kwargs={
            "images_kwargs": {"min_pixels": 64},
        },
        mm_device_do_normalize=False,
    )
    model_config = SimpleNamespace(get_multimodal_config=lambda: mm_config)
    ctx = InputProcessingContext(model_config, tokenizer=None)
    info = Qwen2VLProcessingInfo(ctx)
    monkeypatch.setattr(
        info,
        "get_supported_mm_processor_kwargs",
        lambda: {"images_kwargs": {"size", "min_pixels"}},
    )

    assert info._merge_and_resolve_mm_processor_kwargs(
        {"size": {"shortest_edge": 128}}
    ) == {
        "images_kwargs": {
            "size": {"shortest_edge": 128},
            "min_pixels": 128,
        },
    }


@pytest.mark.parametrize(
    ("mm_kwargs", "default_size", "expected"),
    [
        (
            {},
            {"shortest_edge": 32, "longest_edge": 1024},
            {"shortest_edge": 32, "longest_edge": 1024},
        ),
        (
            {"size": {"shortest_edge": 64}},
            {"shortest_edge": 32, "longest_edge": 1024},
            {"shortest_edge": 64, "longest_edge": 1024},
        ),
        (
            {
                "size": {"shortest_edge": 64, "longest_edge": 2048},
                "min_pixels": 128,
                "max_pixels": 4096,
            },
            {"shortest_edge": 32, "longest_edge": 1024},
            {"shortest_edge": 128, "longest_edge": 4096},
        ),
        (
            {
                "size": {"shortest_edge": 64},
                "max_pixels": 4096,
            },
            None,
            {"shortest_edge": 64, "longest_edge": 4096},
        ),
        (
            {
                "size": {"shortest_edge": 64, "longest_edge": 2048},
                "min_pixels": None,
                "max_pixels": 0,
            },
            {"shortest_edge": 32, "longest_edge": 1024},
            {"shortest_edge": 64, "longest_edge": 0},
        ),
    ],
)
def test_get_vision_size(
    mm_kwargs: dict[str, object],
    default_size: dict[str, object] | None,
    expected: dict[str, object],
) -> None:
    original_mm_kwargs = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in mm_kwargs.items()
    }
    original_default_size = dict(default_size) if default_size is not None else None

    actual = Qwen2VLProcessingInfo._get_vision_size(
        mm_kwargs,
        default_size=default_size,
    )

    assert actual == expected
    assert mm_kwargs == original_mm_kwargs
    assert default_size == original_default_size


@pytest.mark.parametrize(
    ("modality", "scope"),
    [
        ("image", "images_kwargs"),
        ("video", "videos_kwargs"),
    ],
)
def test_get_vision_info_reads_merged_modality_scope(
    monkeypatch: pytest.MonkeyPatch,
    modality: str,
    scope: str,
) -> None:
    vision_config = SimpleNamespace(
        patch_size=14,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )
    ctx = SimpleNamespace(
        get_hf_config=lambda *_: SimpleNamespace(vision_config=vision_config),
        get_hf_processor=lambda *_, **__: SimpleNamespace(
            video_processor=SimpleNamespace(
                size={"shortest_edge": 64, "longest_edge": 2048}
            )
        ),
    )
    info = Qwen2VLProcessingInfo(ctx)
    merged = {
        "images_kwargs": {"size": {"shortest_edge": 111}},
        "videos_kwargs": {"size": {"shortest_edge": 222}},
    }
    monkeypatch.setattr(
        info,
        "_merge_and_resolve_mm_processor_kwargs",
        lambda _: merged,
    )

    seen: list[dict[str, object]] = []

    def get_size(
        mm_kwargs: dict[str, object],
        default_size: dict[str, object] | None = None,
    ) -> dict[str, object]:
        seen.append(mm_kwargs)
        return dict(default_size or {})

    monkeypatch.setattr(info, "_get_vision_size", get_size)
    image_processor = SimpleNamespace(size={"shortest_edge": 32, "longest_edge": 1024})

    info._get_vision_info(
        image_width=28,
        image_height=28,
        num_frames=2,
        do_resize=False,
        image_processor=image_processor,
        mm_kwargs={},
        modality=modality,
    )

    assert seen == [merged[scope]]


def test_jina_vl_processing_order() -> None:
    """Jina's document-first prompt keeps cached features and hashes aligned."""
    ctx = build_model_context(
        "jinaai/jina-reranker-m0",
        runner="pooling",
        limit_mm_per_prompt={"image": 2},
        mm_processor_cache_gb=1,
    )
    cache = MultiModalProcessorOnlyCache(ctx.model_config)
    processor = MULTIMODAL_REGISTRY.create_processor(
        ctx.model_config,
        tokenizer=ctx.tokenizer,
    )

    placeholder = "<|vision_start|><|image_pad|><|vision_end|>"
    query_image = Image.new("RGB", (128, 160), color=(255, 0, 0))
    document_image = Image.new("RGB", (192, 128), color=(0, 255, 0))

    def process(images: list[Image.Image]):
        return processor(
            placeholder * len(images),
            mm_items=processor.info.parse_mm_data({"image": images}),
            cache=cache,
        )

    query = process([query_image])
    document = process([document_image])
    pair = process([query_image, document_image])

    pair_items = pair["mm_kwargs"]["image"]
    assert pair["mm_hashes"]["image"] == [
        document["mm_hashes"]["image"][0],
        query["mm_hashes"]["image"][0],
    ]
    assert batched_tensors_equal(
        pair_items[0].get_data(),
        document["mm_kwargs"]["image"][0].get_data(),
    )
    assert batched_tensors_equal(
        pair_items[1].get_data(),
        query["mm_kwargs"]["image"][0].get_data(),
    )
    assert [item.length for item in pair["mm_placeholders"]["image"]] == [
        document["mm_placeholders"]["image"][0].length,
        query["mm_placeholders"]["image"][0].length,
    ]


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2-VL-2B-Instruct"])
@pytest.mark.parametrize(
    ("mm_processor_kwargs", "expected_toks_per_img", "expected_pixels_shape"),
    [
        ({}, 1426, (5704, 1176)),
        ({"min_pixels": 64**2, "max_pixels": 512**2}, 330, (1320, 1176)),
        (
            {
                "size": {
                    "shortest_edge": 64**2,
                    "longest_edge": 512**2,
                },
            },
            330,
            (1320, 1176),
        ),
    ],
)
@pytest.mark.parametrize("num_imgs", [1, 2])
@pytest.mark.parametrize("kwargs_on_init", [True, False])
def test_processor_override(
    image_assets: ImageTestAssets,
    model_id: str,
    mm_processor_kwargs: dict[str, object],
    expected_toks_per_img: int,
    expected_pixels_shape: tuple[int, int],
    num_imgs: int,
    kwargs_on_init: bool,
):
    """Ensure Qwen2VLMultiModalProcessor handles min/max pixels properly."""
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=mm_processor_kwargs if kwargs_on_init else None,
        limit_mm_per_prompt={"image": num_imgs},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokenizer = processor.info.get_tokenizer()
    hf_processor_mm_kwargs = {} if kwargs_on_init else mm_processor_kwargs

    # Build the image str / prompt based on the number of images we pass
    prompt = "<|vision_start|><|image_pad|><|vision_end|>" * num_imgs
    mm_data = {"image": [image_assets[0].pil_image] * num_imgs}

    processed_inputs = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs=hf_processor_mm_kwargs,
    )

    # Ensure we have the right number of placeholders per num_crops size
    hf_processor = processor.info.get_hf_processor(**hf_processor_mm_kwargs)
    image_token_id = tokenizer.convert_tokens_to_ids(hf_processor.image_token)
    img_tok_count = processed_inputs["prompt_token_ids"].count(image_token_id)
    pixel_values = processed_inputs["mm_kwargs"].get_data()["pixel_values"]
    assert isinstance(pixel_values, torch.Tensor)
    pixel_shape = pixel_values.shape

    assert img_tok_count == expected_toks_per_img * num_imgs
    assert pixel_shape[0] == expected_pixels_shape[0] * num_imgs
    assert pixel_shape[1] == expected_pixels_shape[1]


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2-VL-2B-Instruct"])
@pytest.mark.parametrize(
    "mm_processor_kwargs",
    [
        {"min_pixels": 28 * 28, "max_pixels": 1280 * 28 * 28},
        {"min_pixels": 28 * 28, "max_pixels": 1283 * 28 * 28},
        {"size": {"shortest_edge": 28 * 28, "longest_edge": 1280 * 28 * 28}},
        {"size": {"shortest_edge": 28 * 28, "longest_edge": 1283 * 28 * 28}},
    ],
)
def test_get_image_size_with_most_features(
    image_assets: ImageTestAssets,
    model_id: str,
    mm_processor_kwargs: dict[str, object],
):
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={"image": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    assert isinstance(processor.info, Qwen2VLProcessingInfo)

    hf_processor = processor.info.get_hf_processor(**mm_processor_kwargs)
    merge_size = processor.info.get_hf_config().vision_config.spatial_merge_size

    max_image_size = processor.info.get_image_size_with_most_features()
    max_tokens = processor.info.get_num_image_tokens(
        image_width=max_image_size.width,
        image_height=max_image_size.height,
        image_processor=hf_processor.image_processor,
        mm_kwargs=mm_processor_kwargs,
    )

    prompt = "<|vision_start|><|image_pad|><|vision_end|>"
    for asset in image_assets:
        mm_data = {"image": [asset.pil_image]}
        processed_inputs = processor(
            prompt,
            mm_items=processor.info.parse_mm_data(mm_data),
            hf_processor_mm_kwargs=mm_processor_kwargs,
        )
        image_grid_thw = processed_inputs["mm_kwargs"].get_data()["image_grid_thw"]
        assert isinstance(image_grid_thw, torch.Tensor)
        grid_thw = image_grid_thw.tolist()
        t, h, w = grid_thw[0]
        tokens = (t * h * w) // (merge_size**2)
        assert tokens < max_tokens


@pytest.mark.parametrize(
    ("model_id", "max_model_len", "mm_processor_kwargs"),
    [
        ("Qwen/Qwen2-VL-2B-Instruct", 20000, None),
        ("Qwen/Qwen2.5-VL-3B-Instruct", 20000, None),
        ("Qwen/Qwen2.5-VL-3B-Instruct", 20000, {"max_pixels": 4096 * 28 * 28}),
        (
            "Qwen/Qwen2.5-VL-3B-Instruct",
            20000,
            {
                "videos_kwargs": {
                    "size": {
                        "shortest_edge": 4 * 28 * 28,
                        "longest_edge": 4096 * 28 * 28,
                    }
                }
            },
        ),
        ("Qwen/Qwen2.5-VL-3B-Instruct", 20000, {"videos_kwargs": {"do_resize": False}}),
        ("LGAI-EXAONE/EXAONE-4.5-33B", 20000, None),
        ("inclusionAI/Ling-3.0-flash-VL", 2048, None),
    ],
)
def test_max_video_tokens_fills_context(
    model_id: str,
    max_model_len: int,
    mm_processor_kwargs: dict[str, object] | None,
) -> None:
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=mm_processor_kwargs,
        model_config_kwargs={"max_model_len": max_model_len},
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    assert isinstance(processor.info, Qwen2VLProcessingInfo)

    max_video_tokens = processor.info.get_mm_max_tokens_per_item(
        max_model_len, {"video": 1}
    )["video"]
    dummy_inputs = processor.get_dummy_mm_inputs({"video": 1})
    dummy_video_tokens = sum(
        placeholder.get_num_embeds()
        for placeholder in dummy_inputs["mm_placeholders"]["video"]
    )

    assert max_video_tokens == max_model_len
    assert dummy_video_tokens == max_video_tokens


@pytest.mark.parametrize(
    ("mm_processor_kwargs", "expected"),
    [
        ({"cap_pixels_per_frame": True, "max_video_tokens": 4096}, 3686),
        ({"cap_pixels_per_frame": True, "max_video_tokens": 8192}, 7372),
        ({"cap_pixels_per_frame": True, "max_video_tokens": 32768}, 20000),
        ({"max_video_tokens": 4096}, 20000),
    ],
)
def test_max_video_tokens_honors_video_token_cap(
    mm_processor_kwargs: dict[str, object], expected: int
) -> None:
    """With `cap_pixels_per_frame` the HF processor keeps every video within
    90% of `max_video_tokens`, so profiling must not size the dummy video from
    `max_model_len` alone."""
    ctx = build_model_context(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        mm_processor_kwargs=mm_processor_kwargs,
        model_config_kwargs={"max_model_len": 20000},
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    assert isinstance(processor.info, Qwen2VLProcessingInfo)

    max_tokens = processor.info.get_mm_max_tokens_per_item(20000, {"video": 1})
    max_video_tokens = max_tokens["video"]

    assert max_video_tokens == expected
    assert (
        _count_video_tokens(processor.get_dummy_mm_inputs({"video": 1}))
        == max_video_tokens
    )


_SCOPED_HALF_VIDEO_SIZE = {
    "videos_kwargs": {
        "size": {"shortest_edge": 56 * 56, "longest_edge": 8192 * 28 * 28}
    }
}


def _count_video_tokens(processor_inputs) -> int:
    return sum(
        placeholder.get_num_embeds()
        for placeholder in processor_inputs["mm_placeholders"]["video"]
    )


def test_dummy_video_follows_size_hint() -> None:
    width, height, num_frames = 1400, 2800, 2
    ctx = build_model_context(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        model_config_kwargs={"max_model_len": 40000},
        limit_mm_per_prompt={
            "image": 0,
            "video": {
                "count": 1,
                "width": width,
                "height": height,
                "num_frames": num_frames,
            },
        },
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    video = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    metadata = {
        "fps": 2.0,
        "duration": num_frames / 2.0,
        "total_num_frames": num_frames,
        "frames_indices": list(range(num_frames)),
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    processed = processor(
        "<|vision_start|><|video_pad|><|vision_end|>",
        mm_items=processor.info.parse_mm_data({"video": [(video, metadata)]}),
        hf_processor_mm_kwargs={},
    )

    assert _count_video_tokens(
        processor.get_dummy_mm_inputs({"video": 1})
    ) == _count_video_tokens(processed)


@pytest.mark.parametrize(("width", "height"), [(448, 1792), (1792, 448)])
def test_dummy_video_follows_size_hint_with_scoped_video_size(
    width: int, height: int
) -> None:
    num_frames = 2
    ctx = build_model_context(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        mm_processor_kwargs={
            "videos_kwargs": {"size": {"shortest_edge": 3136, "longest_edge": 802816}}
        },
        model_config_kwargs={"max_model_len": 40000},
        limit_mm_per_prompt={
            "image": 0,
            "video": {
                "count": 1,
                "width": width,
                "height": height,
                "num_frames": num_frames,
            },
        },
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    video = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    metadata = {
        "fps": 2.0,
        "duration": num_frames / 2.0,
        "total_num_frames": num_frames,
        "frames_indices": list(range(num_frames)),
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    processed = processor(
        "<|vision_start|><|video_pad|><|vision_end|>",
        mm_items=processor.info.parse_mm_data({"video": [(video, metadata)]}),
        hf_processor_mm_kwargs={},
    )

    assert _count_video_tokens(
        processor.get_dummy_mm_inputs({"video": 1})
    ) == _count_video_tokens(processed)


@pytest.mark.parametrize(
    ("max_model_len", "mm_processor_kwargs", "video_options"),
    [
        (40000, None, {"count": 1, "width": 3584, "height": 3584}),
        (5000, {"min_pixels": 4096 * 28 * 28, "max_pixels": 4096 * 28 * 28}, 1),
    ],
)
def test_max_video_tokens_matches_dummy_video(
    max_model_len: int,
    mm_processor_kwargs: dict[str, object] | None,
    video_options: dict[str, int] | int,
) -> None:
    ctx = build_model_context(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        mm_processor_kwargs=mm_processor_kwargs,
        model_config_kwargs={"max_model_len": max_model_len},
        limit_mm_per_prompt={"image": 0, "video": video_options},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    assert isinstance(processor.info, Qwen2VLProcessingInfo)

    max_video_tokens = processor.info.get_mm_max_tokens_per_item(
        max_model_len, {"video": 1}
    )["video"]

    assert max_video_tokens <= max_model_len
    assert (
        _count_video_tokens(processor.get_dummy_mm_inputs({"video": 1}))
        == max_video_tokens
    )


def test_max_video_tokens_reads_scoped_video_size() -> None:
    size = _SCOPED_HALF_VIDEO_SIZE["videos_kwargs"]["size"]

    def video_tokens(mm_processor_kwargs: dict[str, object]) -> tuple[int, int]:
        ctx = build_model_context(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            mm_processor_kwargs=mm_processor_kwargs,
            limit_mm_per_prompt={"image": 0, "video": 1},
        )
        processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
        max_tokens = processor.info.get_mm_max_tokens_per_item(
            ctx.model_config.max_model_len, {"video": 1}
        )
        assert max_tokens is not None
        dummy = processor.get_dummy_mm_inputs({"video": 1})
        return max_tokens["video"], _count_video_tokens(dummy)

    assert video_tokens({"videos_kwargs": {"size": size}}) == video_tokens(
        {"size": size}
    )


def _build_qwen2_vl_with_video_size(
    tmp_path: Path,
    video_longest_edge: int,
    max_model_len: int = 32768,
    video_options: dict[str, int] | None = None,
    model_id: str = "Qwen/Qwen2-VL-2B-Instruct",
    **model_config_kwargs: Any,
):
    hf_processor = AutoProcessor.from_pretrained(model_id)
    hf_processor.video_processor.size = {
        "shortest_edge": hf_processor.video_processor.size["shortest_edge"],
        "longest_edge": video_longest_edge,
    }
    hf_processor.save_pretrained(tmp_path)
    AutoConfig.from_pretrained(model_id).save_pretrained(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path),
        max_model_len=max_model_len,
        limit_mm_per_prompt={
            "image": 0,
            "video": {"count": 1, **video_options} if video_options else 1,
        },
        **model_config_kwargs,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    max_tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=max_model_len, mm_counts={"video": 1}
    )
    assert max_tokens is not None
    return processor, max_tokens["video"]


def _process_video(processor, num_frames: int, width: int, height: int):
    video = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    metadata = {
        "fps": 2.0,
        "duration": num_frames / 2.0,
        "total_num_frames": num_frames,
        "frames_indices": list(range(num_frames)),
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    return processor(
        "<|vision_start|><|video_pad|><|vision_end|>",
        mm_items=processor.info.parse_mm_data({"video": [(video, metadata)]}),
        hf_processor_mm_kwargs={},
    )


@pytest.mark.parametrize(
    ("max_model_len", "num_frames", "width", "height"),
    [(32768, 15, 896, 672), (8193, 26, 840, 588)],
)
def test_video_budget_uses_smaller_video_processor_limit(
    tmp_path: Path,
    max_model_len: int,
    num_frames: int,
    width: int,
    height: int,
) -> None:
    processor, max_video_tokens = _build_qwen2_vl_with_video_size(
        tmp_path, 768 * 28 * 28, max_model_len
    )
    _, encoder_cache_size = compute_mm_encoder_budget(
        SchedulerConfig(
            max_model_len=max_model_len,
            max_num_batched_tokens=4096,
            is_encoder_decoder=False,
        ),
        {"video": max_video_tokens},
    )
    dummy = processor.get_dummy_mm_inputs({"video": 1})
    video = _process_video(processor, num_frames, width, height)

    assert len(video["prompt_token_ids"]) <= max_model_len
    assert _count_video_tokens(video) <= encoder_cache_size
    assert _count_video_tokens(dummy) == max_video_tokens


@pytest.mark.parametrize(
    ("video_options", "num_frames", "dummy_tokens"),
    [
        ({"width": 896, "height": 672}, 15, 5376),
        ({"width": 896}, 15, 5005),
        ({"num_frames": 16}, 16, 6144),
    ],
)
def test_video_hints_keep_split_budget(
    tmp_path: Path,
    video_options: dict[str, int],
    num_frames: int,
    dummy_tokens: int,
) -> None:
    processor, max_video_tokens = _build_qwen2_vl_with_video_size(
        tmp_path, 768 * 28 * 28, video_options=video_options
    )
    _, encoder_cache_size = compute_mm_encoder_budget(
        SchedulerConfig(
            max_model_len=32768,
            max_num_batched_tokens=4096,
            is_encoder_decoder=False,
        ),
        {"video": max_video_tokens},
    )
    dummy = processor.get_dummy_mm_inputs({"video": 1})
    video = _process_video(processor, num_frames, 896, 672)

    assert _count_video_tokens(video) <= encoder_cache_size
    assert _count_video_tokens(dummy) == dummy_tokens
    assert _count_video_tokens(dummy) <= max_video_tokens


@pytest.mark.parametrize(
    "video_options", [{"width": 896, "height": 672}, {"width": 896}, {"height": 672}]
)
def test_size_hints_keep_dummy_video_with_larger_video_limit(
    tmp_path: Path,
    video_options: dict[str, int],
) -> None:
    ctx = build_model_context(
        "Qwen/Qwen2-VL-2B-Instruct",
        model_config_kwargs={"max_model_len": 32768},
        limit_mm_per_prompt={"image": 0, "video": {"count": 1, **video_options}},
    )
    standard = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    processor, max_video_tokens = _build_qwen2_vl_with_video_size(
        tmp_path, 32768 * 28 * 28, video_options=video_options
    )

    def video_grid(processor_inputs) -> list[list[int]]:
        return processor_inputs["mm_kwargs"].get_data()["video_grid_thw"].tolist()

    dummy = processor.get_dummy_mm_inputs({"video": 1})
    assert video_grid(dummy) == video_grid(standard.get_dummy_mm_inputs({"video": 1}))
    assert _count_video_tokens(dummy) <= max_video_tokens


@pytest.mark.parametrize(
    "video_options", [{"width": 896, "height": 672}, {"width": 896}, {"height": 672}]
)
def test_size_hints_keep_dummy_video_within_context_with_smaller_video_limit(
    tmp_path: Path,
    video_options: dict[str, int],
) -> None:
    processor, max_video_tokens = _build_qwen2_vl_with_video_size(
        tmp_path, 768 * 28 * 28, max_model_len=1500, video_options=video_options
    )
    dummy_tokens = _count_video_tokens(processor.get_dummy_mm_inputs({"video": 1}))

    assert dummy_tokens <= max_video_tokens <= 1500


@pytest.mark.parametrize(
    ("max_model_len", "expected_dummy_tokens"), [(32768, 32768), (1500, 16384)]
)
def test_unresized_hinted_dummy_video_stays_within_budget_with_smaller_video_limit(
    tmp_path: Path, max_model_len: int, expected_dummy_tokens: int
) -> None:
    processor, max_video_tokens = _build_qwen2_vl_with_video_size(
        tmp_path,
        768 * 28 * 28,
        max_model_len=max_model_len,
        video_options={"width": 3584, "height": 3584},
        mm_processor_kwargs={"videos_kwargs": {"do_resize": False}},
    )
    dummy_tokens = _count_video_tokens(processor.get_dummy_mm_inputs({"video": 1}))

    assert dummy_tokens == expected_dummy_tokens
    assert dummy_tokens <= max_video_tokens


@pytest.mark.parametrize("max_model_len", [20000, 1500])
def test_video_budget_fits_context_with_larger_video_limit(
    tmp_path: Path, max_model_len: int
) -> None:
    processor, max_video_tokens = _build_qwen2_vl_with_video_size(
        tmp_path, 32768 * 28 * 28, max_model_len=max_model_len
    )

    assert max_video_tokens == max_model_len
    assert (
        _count_video_tokens(processor.get_dummy_mm_inputs({"video": 1}))
        == max_model_len
    )


@pytest.mark.parametrize(
    "video_options", [{"width": 896}, {"height": 672}, {"width": 7168, "height": 3584}]
)
def test_hinted_dummy_video_stays_within_budget_with_larger_video_limit(
    tmp_path: Path, video_options: dict[str, int]
) -> None:
    processor, max_video_tokens = _build_qwen2_vl_with_video_size(
        tmp_path, 32768 * 28 * 28, max_model_len=1500, video_options=video_options
    )

    assert _count_video_tokens(processor.get_dummy_mm_inputs({"video": 1})) <= (
        max_video_tokens
    )


@pytest.mark.parametrize("max_model_len", [20000, 1500])
@pytest.mark.parametrize(
    ("model_id", "pruning_kwargs"),
    [
        ("Qwen/Qwen2-VL-2B-Instruct", {}),
        ("Qwen/Qwen2.5-VL-3B-Instruct", {"video_pruning_rate": 0.25}),
    ],
)
def test_video_budget_fits_context_with_larger_scoped_video_size(
    max_model_len: int,
    model_id: str,
    pruning_kwargs: dict[str, float],
) -> None:
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs={
            "videos_kwargs": {
                "size": {"shortest_edge": 3136, "longest_edge": 32768 * 28 * 28}
            }
        },
        model_config_kwargs={"max_model_len": max_model_len, **pruning_kwargs},
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    max_tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=max_model_len, mm_counts={"video": 1}
    )
    dummy = processor.get_dummy_mm_inputs({"video": 1})

    assert max_tokens is not None
    assert max_tokens["video"] == max_model_len
    assert _count_video_tokens(dummy) <= max_model_len


@pytest.mark.parametrize("video_pruning_rate", [0.25, 0.75])
def test_pruned_video_budget_covers_frames_with_smaller_video_limit(
    tmp_path: Path, video_pruning_rate: float
) -> None:
    processor, max_video_tokens = _build_qwen2_vl_with_video_size(
        tmp_path,
        768 * 28 * 28,
        model_id="Qwen/Qwen2.5-VL-3B-Instruct",
        video_pruning_rate=video_pruning_rate,
    )

    dummy_tokens = _count_video_tokens(processor.get_dummy_mm_inputs({"video": 1}))

    assert _count_video_tokens(_process_video(processor, 64, 896, 672)) <= (
        max_video_tokens
    )
    assert dummy_tokens <= max_video_tokens == 32768


@pytest.mark.parametrize("video_size", [None, 4096 * 28 * 28, 32768 * 28 * 28])
@pytest.mark.parametrize(
    ("max_model_len", "num_frames"), [(1024, 10), (4096, 42), (8192, 84)]
)
def test_pruned_dummy_video_covers_admitted_video_at_short_context(
    max_model_len: int, num_frames: int, video_size: int | None
) -> None:
    ctx = build_model_context(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        mm_processor_kwargs=(
            {
                "videos_kwargs": {
                    "size": {"shortest_edge": 3136, "longest_edge": video_size}
                }
            }
            if video_size
            else None
        ),
        model_config_kwargs={
            "max_model_len": max_model_len,
            "video_pruning_rate": 0.25,
        },
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    def encoder_patches(processor_inputs) -> int:
        grid = processor_inputs["mm_kwargs"].get_data()["video_grid_thw"]
        return sum(t * h * w for t, h, w in grid.tolist())

    max_tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=max_model_len, mm_counts={"video": 1}
    )
    dummy = processor.get_dummy_mm_inputs({"video": 1})
    video = _process_video(processor, num_frames, 448, 448)

    assert max_tokens is not None
    assert len(video["prompt_token_ids"]) <= max_model_len
    assert encoder_patches(dummy) >= encoder_patches(video)
    assert dummy["mm_placeholders"]["video"][0].get_num_embeds() <= max_tokens["video"]
    if video_size:
        assert max_tokens["video"] <= max_model_len


@pytest.mark.parametrize(
    ("video_pruning_rate", "max_pixels", "num_frames", "width", "height"),
    [(0.9, 8192 * 28 * 28, 16, 896, 868), (0.95, 32768 * 28 * 28, 40, 840, 700)],
)
def test_high_rate_pruned_dummy_covers_admitted_video(
    video_pruning_rate: float, max_pixels: int, num_frames: int, width: int, height: int
) -> None:
    ctx = build_model_context(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        mm_processor_kwargs={"videos_kwargs": {"max_pixels": max_pixels}},
        model_config_kwargs={
            "max_model_len": 1024,
            "video_pruning_rate": video_pruning_rate,
        },
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    def encoder_patches(processor_inputs) -> int:
        grid = processor_inputs["mm_kwargs"].get_data()["video_grid_thw"]
        return sum(t * h * w for t, h, w in grid.tolist())

    dummy = processor.get_dummy_mm_inputs({"video": 1})
    video = _process_video(processor, num_frames, width, height)

    assert len(video["prompt_token_ids"]) <= 1024
    assert encoder_patches(dummy) >= encoder_patches(video)


@pytest.mark.parametrize("max_model_len", [32768, 128000])
def test_pruning_keeps_video_profiling_within_unpruned_admission(
    max_model_len: int,
) -> None:
    def build(**pruning_kwargs: float):
        ctx = build_model_context(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            mm_processor_kwargs={"videos_kwargs": {"max_pixels": 401408}},
            model_config_kwargs={"max_model_len": max_model_len, **pruning_kwargs},
            limit_mm_per_prompt={"image": 0, "video": 1},
        )
        return MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    pruned, unpruned = build(video_pruning_rate=0.5), build()
    unpruned_tokens = unpruned.info.get_mm_max_tokens_per_item(
        seq_len=max_model_len, mm_counts={"video": 1}
    )
    pruned_tokens = pruned.info.get_mm_max_tokens_per_item(
        seq_len=max_model_len, mm_counts={"video": 1}
    )
    grid = pruned.get_dummy_mm_inputs({"video": 1})["mm_kwargs"].get_data()[
        "video_grid_thw"
    ]
    dummy_tokens = sum(t * h * w for t, h, w in grid.tolist()) // 4

    assert unpruned_tokens is not None and pruned_tokens is not None
    assert unpruned_tokens["video"] <= pruned_tokens["video"] <= max_model_len
    assert dummy_tokens <= unpruned_tokens["video"] / (1 - 0.5)


def test_unresized_dummy_video_covers_raw_video() -> None:
    ctx = build_model_context(
        "Qwen/Qwen2-VL-2B-Instruct",
        mm_processor_kwargs={
            "images_kwargs": {"max_pixels": 802816},
            "videos_kwargs": {"max_pixels": 100352, "do_resize": False},
        },
        model_config_kwargs={"max_model_len": 8192},
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    max_tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=8192, mm_counts={"video": 1}
    )
    dummy_tokens = _count_video_tokens(processor.get_dummy_mm_inputs({"video": 1}))
    video_tokens = _count_video_tokens(_process_video(processor, 4, 896, 896))

    assert max_tokens is not None
    assert video_tokens <= dummy_tokens <= max_tokens["video"] <= 8192


def test_size_hints_keep_scoped_budget() -> None:
    ctx = build_model_context(
        "Qwen/Qwen2-VL-2B-Instruct",
        mm_processor_kwargs={
            "videos_kwargs": {
                "size": {"shortest_edge": 3136, "longest_edge": 768 * 28 * 28}
            }
        },
        model_config_kwargs={"max_model_len": 1500},
        limit_mm_per_prompt={
            "image": 0,
            "video": {"count": 1, "width": 896, "height": 672},
        },
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    max_tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=1500, mm_counts={"video": 1}
    )
    assert max_tokens is not None
    _, encoder_cache_size = compute_mm_encoder_budget(
        SchedulerConfig(
            max_model_len=1500,
            max_num_batched_tokens=1024,
            is_encoder_decoder=False,
        ),
        {"video": max_tokens["video"]},
    )
    video = _process_video(processor, 4, 840, 672)

    assert len(video["prompt_token_ids"]) <= 1500
    assert _count_video_tokens(video) <= encoder_cache_size


def test_size_hint_keeps_pruned_video_budget() -> None:
    def video_budget(video_limit: int | dict[str, int]) -> int:
        ctx = build_model_context(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            mm_processor_kwargs={
                "videos_kwargs": {
                    "size": {"shortest_edge": 3136, "longest_edge": 32768 * 28 * 28}
                }
            },
            model_config_kwargs={"max_model_len": 1500, "video_pruning_rate": 0.5},
            limit_mm_per_prompt={"image": 0, "video": video_limit},
        )
        processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
        tokens = processor.info.get_mm_max_tokens_per_item(
            seq_len=1500, mm_counts={"video": 1}
        )
        assert tokens is not None
        return tokens["video"]

    assert video_budget({"count": 1, "width": 896, "height": 672}) == 1500
    assert video_budget(1) == 1500


@pytest.mark.parametrize(
    ("model_id", "max_model_len", "mm_processor_kwargs", "video_shape", "dummy_tokens"),
    [
        (
            "Qwen/Qwen2-VL-2B-Instruct",
            1023,
            {
                "images_kwargs": {"max_pixels": 100352},
                "videos_kwargs": {"max_pixels": 200704},
            },
            (14, 448, 224),
            512,
        ),
        ("Qwen/Qwen2.5-VL-3B-Instruct", 40000, None, (8, 896, 672), 32768),
    ],
)
def test_frame_hint_keeps_video_budget(
    model_id: str,
    max_model_len: int,
    mm_processor_kwargs: dict[str, object] | None,
    video_shape: tuple[int, int, int],
    dummy_tokens: int,
) -> None:
    budgets = []
    for video_options in (1, {"count": 1, "num_frames": 4}):
        ctx = build_model_context(
            model_id,
            mm_processor_kwargs=mm_processor_kwargs,
            model_config_kwargs={"max_model_len": max_model_len},
            limit_mm_per_prompt={"image": 0, "video": video_options},
        )
        processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
        max_tokens = processor.info.get_mm_max_tokens_per_item(
            seq_len=max_model_len, mm_counts={"video": 1}
        )
        assert max_tokens is not None
        budgets.append(max_tokens["video"])
    dummy = processor.get_dummy_mm_inputs({"video": 1})
    video = _process_video(processor, *video_shape)

    assert budgets[1] == budgets[0]
    assert _count_video_tokens(dummy) == dummy_tokens
    assert _count_video_tokens(video) <= budgets[1]


@pytest.mark.parametrize(
    (
        "model_id",
        "max_model_len",
        "mm_processor_kwargs",
        "limit_mm_per_prompt",
        "profiled_tokens",
    ),
    [
        (
            "Qwen/Qwen2-VL-2B-Instruct",
            1023,
            {
                "images_kwargs": {"max_pixels": 900 * 28 * 28},
                "videos_kwargs": {"max_pixels": 256 * 28 * 28},
            },
            {"image": 1, "video": {"count": 1, "num_frames": 4}},
            {"image": 900, "video": 512},
        ),
        (
            "Qwen/Qwen2-VL-2B-Instruct",
            1023,
            None,
            {"image": {"count": 1, "width": 448, "height": 448}, "video": 1},
            {"image": 256, "video": 1023},
        ),
        (
            "Qwen/Qwen3-VL-4B-Instruct",
            4096,
            None,
            {"image": {"count": 1, "width": 448, "height": 448}, "video": 1},
            {"image": 196},
        ),
    ],
)
def test_size_hints_profile_every_modality_within_context(
    model_id: str,
    max_model_len: int,
    mm_processor_kwargs: dict[str, object] | None,
    limit_mm_per_prompt: dict[str, object],
    profiled_tokens: dict[str, int],
) -> None:
    ctx = build_model_context(
        model_id,
        mm_processor_kwargs=mm_processor_kwargs,
        model_config_kwargs={"max_model_len": max_model_len},
        limit_mm_per_prompt=limit_mm_per_prompt,
    )
    scheduler_config = SchedulerConfig(
        max_model_len=max_model_len,
        max_num_batched_tokens=max_model_len,
        max_num_seqs=1,
        is_encoder_decoder=False,
    )
    budget = MultiModalBudget(
        VllmConfig(model_config=ctx.model_config, scheduler_config=scheduler_config),
        MULTIMODAL_REGISTRY,
        enable_cache=False,
    )
    dummy_inputs = budget.get_dummy_encoder_profile_inputs()
    profiled: dict[str, int] = {}
    for inputs in (
        dummy_inputs,
        *budget.get_dummy_encoder_profile_modality_inputs(dummy_inputs),
    ):
        for modality, item in inputs:
            tokens = int(item.get_data()[f"{modality}_grid_thw"].prod()) // 4
            profiled[modality] = max(profiled.get(modality, 0), tokens)

    assert profiled == profiled_tokens


def test_dummy_video_frames_follow_larger_video_processor_limit(
    tmp_path: Path,
) -> None:
    processor, max_video_tokens = _build_qwen2_vl_with_video_size(
        tmp_path, 32768 * 28 * 28
    )
    dummy = processor.get_dummy_mm_inputs({"video": 1})
    video = _process_video(processor, 2, 7168, 3584)

    def frame_patches(processor_inputs) -> int:
        grid = processor_inputs["mm_kwargs"].get_data()["video_grid_thw"]
        _, grid_height, grid_width = grid[0].tolist()
        return grid_height * grid_width

    assert _count_video_tokens(video) <= max_video_tokens
    assert _count_video_tokens(dummy) == max_video_tokens
    assert frame_patches(dummy) >= frame_patches(video)


def test_max_video_tokens_with_pruning_keeps_full_size_frames() -> None:
    max_model_len = 40000
    ctx = build_model_context(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        model_config_kwargs={"max_model_len": max_model_len},
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    ctx.model_config.multimodal_config.video_pruning_rate = 0.75
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    info = processor.info
    assert isinstance(info, Qwen2VLProcessingInfo)

    max_size = info.get_image_size_with_most_features()
    assert info.get_max_video_tokens(
        max_model_len, {"video": 1}
    ) == info.get_num_video_tokens(
        image_width=max_size.width,
        image_height=max_size.height,
        num_frames=info.get_num_frames_with_most_features(max_model_len, 1),
        image_processor=info.get_image_processor(),
        mm_kwargs={},
    )


def _build_qwen2_5_vl_video_mm_data(num_frames: int, fps: float) -> dict[str, Any]:
    video = np.zeros((num_frames, 56, 56, 3), dtype=np.uint8)
    metadata = {
        "fps": fps,
        "duration": num_frames / fps,
        "total_num_frames": num_frames,
        "frames_indices": list(range(num_frames)),
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    return {"video": [(video, metadata)]}


@pytest.mark.parametrize(
    ("kwargs", "unsupported"),
    [
        ({}, None),
        ({"fps": 2.0}, None),
        ({"ordinary_options": [1, 2]}, None),
        ({"fps": [2.0, 4.0], "videos_kwargs": {"fps": 2.0}}, None),
        ({"fps": [2.0, 4.0]}, "fps"),
        ({"videos_kwargs": {"num_frames": [8, 16]}}, "num_frames"),
        ({"second_per_grid_ts": [0.5, 1.25]}, "second_per_grid_ts"),
    ],
)
@pytest.mark.skip_global_cleanup
def test_qwen2_5_vl_epd_partition_for_undeclared_processor(kwargs, unsupported):
    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 0, "video": 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    mm_items = processor.info.parse_mm_data(
        _build_qwen2_5_vl_video_mm_data(num_frames=4, fps=2.0)
    )
    prompt = "<|vision_start|><|video_pad|><|vision_end|>"
    uuids = {"video": ["test-video"]}

    def run(hf_kwargs):
        return processor(
            prompt,
            mm_items=mm_items,
            mm_uuid_items=uuids,
            hf_processor_mm_kwargs=hf_kwargs,
        )

    positional_kwargs = {**kwargs, "_epd_video_partition": [1, 2]}
    if unsupported:
        with pytest.raises(
            VLLMValidationError, match=f"does not support.*{unsupported}"
        ):
            run(positional_kwargs)
        return

    direct = run(kwargs)
    encoder = run(positional_kwargs)
    for key in ("prompt_token_ids", "mm_hashes", "mm_placeholders"):
        assert direct[key] == encoder[key]
    assert batched_tensors_equal(
        direct["mm_kwargs"].get_data(), encoder["mm_kwargs"].get_data()
    )


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2.5-VL-3B-Instruct"])
def test_qwen2_5_vl_video_fps_to_second_per_grid_ts(model_id: str) -> None:
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 0, "video": 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    temporal_patch_size = (
        processor.info.get_hf_processor().video_processor.temporal_patch_size
    )

    prompt = "<|vision_start|><|video_pad|><|vision_end|>"
    for fps in (1.0, 30.0):
        mm_data = _build_qwen2_5_vl_video_mm_data(num_frames=32, fps=fps)
        processed = processor(prompt, mm_items=processor.info.parse_mm_data(mm_data))
        item = processed["mm_kwargs"]["video"][0]
        assert item is not None
        spg = item.get_data()["second_per_grid_ts"]
        assert float(spg) == pytest.approx(temporal_patch_size / fps, rel=2e-2)


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize(
    "model_id", ["Qwen/Qwen2-VL-2B-Instruct", "Qwen/Qwen2.5-VL-3B-Instruct"]
)
@pytest.mark.parametrize("num_imgs", [1, 2])
def test_mm_device_do_normalize(
    image_assets: ImageTestAssets, model_id: str, num_imgs: int
) -> None:
    """Device-side normalisation must reproduce the on-CPU processor result.

    Runs on any platform: the CPU platform exercises the `forward_native`
    fallback, accelerators exercise the fused kernel.
    """
    device = current_platform.device_type
    ctx = build_model_context(
        model_id,
        limit_mm_per_prompt={"image": num_imgs},
    )
    ctx.model_config.multimodal_config.mm_device_do_normalize = False
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    # Build the image str / prompt based on the number of images we pass
    prompt = "<|vision_start|><|image_pad|><|vision_end|>" * num_imgs
    mm_data = {"image": [image_assets[0].pil_image] * num_imgs}

    processed_inputs_with_normalize = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
    )
    pixel_values_with_normalize = processed_inputs_with_normalize[
        "mm_kwargs"
    ].get_data()["pixel_values"]
    assert isinstance(pixel_values_with_normalize, torch.Tensor)
    dtype = pixel_values_with_normalize.dtype

    processed_inputs_without_normalize = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs={"do_normalize": False, "do_rescale": False},
    )
    pixel_values_without_normalize = processed_inputs_without_normalize[
        "mm_kwargs"
    ].get_data()["pixel_values"]
    assert isinstance(pixel_values_without_normalize, torch.Tensor)

    ctx.model_config.multimodal_config.mm_device_do_normalize = True
    input_norm = build_mm_input_norm(ctx.model_config).to(device)

    # With normalisation disabled, the processor emits raw uint8 pixels,
    # matching the production mm_device_do_normalize path.
    assert pixel_values_without_normalize.dtype == torch.uint8
    pixel_values_do_input_norm = input_norm(
        pixel_values_without_normalize.to(device), dtype
    )

    torch.testing.assert_close(
        pixel_values_with_normalize.to(device), pixel_values_do_input_norm
    )


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2.5-VL-3B-Instruct"])
def test_mm_device_do_resize_honors_do_resize(model_id: str) -> None:
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 1})
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    prompt = "<|vision_start|><|image_pad|><|vision_end|>"
    mm_data = {"image": [Image.new("RGB", (28, 28))]}

    image_grid_thw = []
    for mm_device_do_resize in (False, True):
        ctx.model_config.multimodal_config.mm_device_do_resize = mm_device_do_resize
        processed_inputs = processor(
            prompt,
            mm_items=processor.info.parse_mm_data(mm_data),
            hf_processor_mm_kwargs={"images_kwargs": {"do_resize": False}},
        )
        grid_thw = processed_inputs["mm_kwargs"].get_data()["image_grid_thw"]
        assert isinstance(grid_thw, torch.Tensor)
        image_grid_thw.append(grid_thw)

    assert image_grid_thw[0].tolist() == [[1, 2, 2]]
    assert torch.equal(image_grid_thw[0], image_grid_thw[1])


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2.5-VL-3B-Instruct"])
@pytest.mark.parametrize("image_size", [(113, 57), (42, 42)])
def test_mm_device_do_resize_rejects_unaligned_images(
    model_id: str, image_size: tuple[int, int]
) -> None:
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 1})
    ctx.model_config.multimodal_config.mm_device_do_resize = True
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    mm_data = {"image": [Image.new("RGB", image_size)]}

    with pytest.raises(ValueError, match="Failed to apply"):
        processor(
            "<|vision_start|><|image_pad|><|vision_end|>",
            mm_items=processor.info.parse_mm_data(mm_data),
            hf_processor_mm_kwargs={"images_kwargs": {"do_resize": False}},
        )


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2.5-VL-3B-Instruct"])
def test_mm_device_do_resize_keeps_resample_on_cpu(model_id: str) -> None:
    ctx = build_model_context(model_id, limit_mm_per_prompt={"image": 1})
    ctx.model_config.multimodal_config.mm_device_do_resize = True
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    mm_data = {"image": [Image.new("RGB", (405, 321))]}

    processed_inputs = processor(
        "<|vision_start|><|image_pad|><|vision_end|>",
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs={
            "images_kwargs": {"resample": Image.Resampling.NEAREST}
        },
    )

    assert "pixel_values" in processed_inputs["mm_kwargs"].get_data()
