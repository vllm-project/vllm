# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image as PILImage
from transformers import AutoConfig, AutoProcessor

from vllm import envs
from vllm.config import ModelConfig, SchedulerConfig, VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.encoder_budget import MultiModalBudget, get_mm_max_toks_per_item
from vllm.multimodal.processing.context import (
    TimingContext,
    get_video_frame_dimensions,
)
from vllm.multimodal.processing.inputs import ProcessorInputs

from ...utils import build_model_context


def test_video_preflight_accepts_pil_and_channel_first_frames():
    pil_frames = [PILImage.new("RGB", (128, 64)) for _ in range(2)]
    chw_frames = torch.zeros((2, 3, 64, 128), dtype=torch.uint8)

    assert get_video_frame_dimensions(pil_frames) == (64, 128, 3)
    assert get_video_frame_dimensions(chw_frames) == (64, 128, 3)


@pytest.mark.parametrize(
    "model_id",
    [
        "Qwen/Qwen3-VL-Reranker-2B",
        "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
    ],
)
def test_video_item_limit_defaults_to_32_and_honors_explicit_limit(model_id: str):
    for video_options in (None, {"num_frames": 16}, {"allow_embeds": False}):
        limit = {} if video_options is None else {"video": video_options}
        model_config = ModelConfig(model=model_id, limit_mm_per_prompt=limit)
        info = MULTIMODAL_REGISTRY.get_processing_info(model_config)
        info.validate_num_items("video", 32)
        with pytest.raises(VLLMValidationError, match="At most 32 video"):
            info.validate_num_items("video", 33)

    for video_limit in (33, {"count": 999, "num_frames": 16}):
        model_config = ModelConfig(
            model=model_id, limit_mm_per_prompt={"video": video_limit}
        )
        info = MULTIMODAL_REGISTRY.get_processing_info(model_config)
        info.validate_num_items("video", 33)


@pytest.mark.parametrize(
    ("num_frames", "side", "video_kwargs", "grid", "budget"),
    [
        (2, 84, {"patch_size": 4, "merge_size": 4}, [1, 20, 20], 307_200),
        (1, 64, {"do_resize": False, "temporal_patch_size": 1}, [1, 4, 4], 98_304),
    ],
)
def test_qwen3_vl_video_preflight_uses_patch_overrides(
    monkeypatch: pytest.MonkeyPatch,
    num_frames: int,
    side: int,
    video_kwargs: dict[str, int | bool],
    grid: list[int],
    budget: int,
):
    """Only the resized and padded tensor with the overrides fits the budget."""
    monkeypatch.setenv("VLLM_MAX_MEDIA_PREPROCESSING_BYTES", str(budget))
    config = ModelConfig(
        model="Qwen/Qwen3-VL-Reranker-2B",
        dtype="float32",
        mm_device_do_normalize=False,
        mm_processor_cache_gb=0,
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    frames = np.zeros((num_frames, side, side, 3), dtype=np.uint8)
    metadata = {
        "fps": 2.0,
        "duration": num_frames / 2,
        "total_num_frames": num_frames,
        "frames_indices": list(range(num_frames)),
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    inputs = ProcessorInputs(
        prompt=processor.info.get_tokenizer().encode(
            "<|vision_start|><|video_pad|><|vision_end|>"
        ),
        mm_data_items=processor.info.parse_mm_data({"video": [(frames, metadata)]}),
        hf_processor_mm_kwargs={"videos_kwargs": video_kwargs},
    )

    outputs = processor.apply(inputs, TimingContext(enabled=False))
    (video,) = outputs["mm_kwargs"]["video"]
    assert video is not None
    tensors = video.get_data()
    actual_grid = tensors["video_grid_thw"]
    pixels = tensors["pixel_values_videos"]
    assert isinstance(actual_grid, torch.Tensor)
    assert isinstance(pixels, torch.Tensor)
    assert actual_grid.tolist() == grid
    assert pixels.nbytes * 2 == budget


def _embedding_gemma2_local_processor(tmp_path: Path, **tokenizer_kwargs: object):
    pytest.importorskip("transformers.models.embedding_gemma2")
    from transformers import (
        AutoTokenizer,
        EmbeddingGemma2Config,
        EmbeddingGemma2Processor,
        Gemma4AudioFeatureExtractor,
        Gemma4ImageProcessor,
        Gemma4VisionConfig,
    )
    from transformers.models.embedding_gemma2.video_processing_embedding_gemma2 import (
        EmbeddingGemma2VideoProcessor,
    )

    hf_processor = EmbeddingGemma2Processor(
        feature_extractor=Gemma4AudioFeatureExtractor(),
        image_processor=Gemma4ImageProcessor(),
        tokenizer=AutoTokenizer.from_pretrained(
            "google/gemma-4-E2B-it", **tokenizer_kwargs
        ),
        video_processor=EmbeddingGemma2VideoProcessor(max_soft_tokens=140),
    )
    hf_processor.save_pretrained(tmp_path)
    EmbeddingGemma2Config(
        architectures=["EmbeddingGemma2Model"],
        vision_config=Gemma4VisionConfig(),
        image_token_id=hf_processor.image_token_id,
        video_token_id=hf_processor.video_token_id,
    ).save_pretrained(tmp_path)
    return hf_processor


@pytest.mark.parametrize(
    ("decoded_frames", "sampling_kwargs", "processed_frames"),
    [
        (2, {"do_sample_frames": False}, 2),
        (6, {"do_sample_frames": True, "fps": 1, "max_frames": 4}, 3),
        (6, {"do_sample_frames": True, "fps": 1, "max_frames": 2}, 2),
        (2, {"do_sample_frames": True, "fps": 3, "overflow_strategy": None}, 3),
    ],
    ids=["unsampled", "fps", "frame-cap", "upsample"],
)
def test_embedding_gemma2_video_budget_uses_effective_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decoded_frames: int,
    sampling_kwargs: dict[str, object],
    processed_frames: int,
):
    hf_processor = _embedding_gemma2_local_processor(tmp_path)

    # Only the effective frame count and soft-token limit fit the byte budget.
    # Both the output tensor and its concatenated copy count toward the budget.
    pixel_shape = (processed_frames, 70 * 3**2, 16**2 * 3)
    budget = 2 * processed_frames * pixel_shape[1] * pixel_shape[2] * 4
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", budget)
    config = ModelConfig(
        model=str(tmp_path),
        dtype="float32",
        max_model_len=4096,
        limit_mm_per_prompt={"image": 0, "video": 1, "audio": 0},
        mm_device_do_normalize=False,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    frames = np.zeros((decoded_frames, 64, 64, 3), dtype=np.uint8)
    metadata = {
        "fps": 2.0,
        "duration": decoded_frames / 2.0,
        "total_num_frames": decoded_frames,
        "frames_indices": list(range(decoded_frames)),
    }
    inputs = ProcessorInputs(
        prompt=[hf_processor.video_token_id],
        mm_data_items=processor.info.parse_mm_data({"video": [(frames, metadata)]}),
        hf_processor_mm_kwargs={
            "videos_kwargs": {"max_soft_tokens": 70, **sampling_kwargs}
        },
    )

    (video,) = processor.apply(inputs, TimingContext(enabled=False))["mm_kwargs"][
        "video"
    ]
    assert video is not None
    pixels = video.get_data()["pixel_values_videos"]
    assert isinstance(pixels, torch.Tensor)
    assert pixels.shape == pixel_shape
    assert pixels.nbytes * 2 == budget


@pytest.mark.parametrize("num_frames", [8, -1])
def test_embedding_gemma2_num_frames_tokenizer_default(tmp_path: Path, num_frames: int):
    hf_processor = _embedding_gemma2_local_processor(tmp_path, num_frames=num_frames)
    config = ModelConfig(
        model=str(tmp_path),
        dtype="float32",
        max_model_len=4096,
        limit_mm_per_prompt={"image": 0, "video": 1, "audio": 0},
        mm_device_do_normalize=False,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    frames = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    metadata = {
        "fps": 2.0,
        "duration": 1.0,
        "total_num_frames": 2,
        "frames_indices": [0, 1],
        "do_sample_frames": num_frames == -1,
    }
    inputs = ProcessorInputs(
        prompt=[hf_processor.video_token_id],
        mm_data_items=processor.info.parse_mm_data({"video": [(frames, metadata)]}),
        hf_processor_mm_kwargs={"videos_kwargs": {"fps": 2.0}},
    )

    if num_frames == 8:
        with pytest.raises(ValueError, match="does not accept num_frames"):
            processor.apply(inputs, TimingContext(enabled=False))
    else:
        (video,) = processor.apply(inputs, TimingContext(enabled=False))["mm_kwargs"][
            "video"
        ]
        assert video is not None
        assert video.get_data()["pixel_values_videos"].shape[0] == 2


EMBEDDING_GEMMA2 = "google/embeddinggemma-2"


@pytest.mark.parametrize(
    "mm_processor_kwargs",
    [{"max_soft_tokens": 280}, {"videos_kwargs": {"max_soft_tokens": 280}}],
)
def test_embedding_gemma2_video_budget_reads_configured_max_soft_tokens(
    mm_processor_kwargs: dict[str, object],
):
    ctx = build_model_context(
        EMBEDDING_GEMMA2,
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={"image": 0, "audio": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=ctx.model_config.max_model_len,
        mm_counts={"video": 1},
    )

    assert tokens is not None
    assert tokens["video"] == 32 * (280 + 2)


def test_embedding_gemma2_video_budget_covers_loader_frames():
    assert _embedding_gemma2_video_budget(
        {"videos_kwargs": {"max_frames": 1}}
    ) == _embedding_gemma2_video_budget(None)


@pytest.mark.parametrize(
    ("checkpoint_max_frames", "mm_processor_kwargs"),
    [(64, {"videos_kwargs": {"max_frames": 8}}), (160, None)],
)
def test_embedding_gemma2_video_budget_reads_checkpoint_frame_limit(
    tmp_path: Path,
    checkpoint_max_frames: int,
    mm_processor_kwargs: dict[str, object] | None,
):
    hf_processor = AutoProcessor.from_pretrained(EMBEDDING_GEMMA2)
    hf_processor.video_processor.max_frames = checkpoint_max_frames
    hf_processor.save_pretrained(tmp_path)
    AutoConfig.from_pretrained(EMBEDDING_GEMMA2).save_pretrained(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path),
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={"image": 0, "audio": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)

    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=model_config.max_model_len, mm_counts={"video": 1}
    )

    assert tokens is not None
    assert tokens["video"] == checkpoint_max_frames * (140 + 2)


def test_embedding_gemma2_video_budget_covers_processor_frames():
    loader_cap = {"max_frames": 8}

    assert _embedding_gemma2_video_budget(
        None, loader_cap
    ) == _embedding_gemma2_video_budget(None)
    assert _embedding_gemma2_video_budget(
        {"max_frames": 8}, loader_cap
    ) < _embedding_gemma2_video_budget(None)


@pytest.mark.parametrize(
    "mm_processor_kwargs",
    [
        {"videos_kwargs": {"max_frames": 256}},
        {"videos_kwargs": {"max_soft_tokens": 280}},
    ],
)
def test_embedding_gemma2_video_budget_fits_unchunked_step_at_context(
    mm_processor_kwargs: dict[str, object],
):
    ctx = build_model_context(
        EMBEDDING_GEMMA2,
        mm_processor_kwargs=mm_processor_kwargs,
        model_config_kwargs={"max_model_len": 8192},
        limit_mm_per_prompt={"image": 0, "audio": 0, "video": 1},
    )
    scheduler_config = SchedulerConfig(
        max_model_len=8192,
        max_num_batched_tokens=8192,
        disable_chunked_mm_input=True,
        is_encoder_decoder=False,
    )
    budget = MultiModalBudget(
        VllmConfig(model_config=ctx.model_config, scheduler_config=scheduler_config),
        MULTIMODAL_REGISTRY,
        enable_cache=False,
    )

    assert budget.mm_max_toks_per_item["video"] == 8192


@pytest.mark.parametrize(
    ("mm_processor_kwargs", "video_media_io_kwargs"),
    [
        (None, None),
        ({"videos_kwargs": {"max_frames": 64}}, None),
        (None, {"max_frames": 64}),
        ({"videos_kwargs": {"max_soft_tokens": 70}}, None),
        ({"videos_kwargs": {"max_soft_tokens": 280}}, None),
    ],
)
def test_embedding_gemma2_dummy_video_fills_video_budget(
    mm_processor_kwargs: dict[str, object] | None,
    video_media_io_kwargs: dict[str, object] | None,
):
    processor = _embedding_gemma2_processor(mm_processor_kwargs, video_media_io_kwargs)
    dummy = processor.get_dummy_mm_inputs({"video": 1})

    assert dummy["mm_placeholders"]["video"][
        0
    ].length == _embedding_gemma2_video_budget(
        mm_processor_kwargs, video_media_io_kwargs
    )


@pytest.mark.parametrize(
    ("max_model_len", "max_preprocessing_bytes", "num_frames"),
    [(2048, None, 14), (None, 40_000_000, 20)],
)
def test_embedding_gemma2_dummy_video_stays_within_context_and_preprocessing_limit(
    monkeypatch: pytest.MonkeyPatch,
    max_model_len: int | None,
    max_preprocessing_bytes: int | None,
    num_frames: int,
):
    if max_preprocessing_bytes is not None:
        monkeypatch.setattr(
            envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", max_preprocessing_bytes
        )
    ctx = build_model_context(
        EMBEDDING_GEMMA2,
        mm_processor_kwargs={"videos_kwargs": {"max_frames": 128}},
        model_config_kwargs={"max_model_len": max_model_len} if max_model_len else None,
        limit_mm_per_prompt={"image": 0, "audio": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    dummy = processor.get_dummy_mm_inputs({"video": 1})

    assert dummy["mm_kwargs"].get_data()["pixel_values_videos"].shape[0] == num_frames


def _embedding_gemma2_processor(
    mm_processor_kwargs: dict[str, object] | None,
    video_media_io_kwargs: dict[str, object] | None = None,
):
    ctx = build_model_context(
        EMBEDDING_GEMMA2,
        model_config_kwargs=(
            {"media_io_kwargs": {"video": video_media_io_kwargs}}
            if video_media_io_kwargs
            else None
        ),
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={"image": 0, "audio": 0, "video": 1},
    )
    return MULTIMODAL_REGISTRY.create_processor(ctx.model_config)


def _embedding_gemma2_video_inputs(
    processor, kwargs: dict[str, object], *, do_sample_frames: bool
) -> ProcessorInputs:
    frames = np.zeros((2, 96, 96, 3), dtype=np.uint8)
    metadata = {
        "fps": 2.0,
        "duration": 1.0,
        "total_num_frames": 2,
        "frames_indices": [0, 1],
        "video_backend": "opencv",
        "do_sample_frames": do_sample_frames,
    }
    return ProcessorInputs(
        prompt=processor.info.get_tokenizer().encode(
            "<|video|>", add_special_tokens=False
        ),
        mm_data_items=processor.info.parse_mm_data({"video": [(frames, metadata)]}),
        hf_processor_mm_kwargs=kwargs,
    )


@pytest.mark.parametrize(
    ("configured", "request_kwargs", "invalid"),
    [
        ({}, {"videos_kwargs": {"num_frames": 8}}, True),
        ({"num_frames": 8}, {}, True),
        ({"videos_kwargs": {"num_frames": 8}}, {}, True),
        ({}, {"num_frames": 8, "videos_kwargs": {"num_frames": None}}, False),
        ({"num_frames": 8}, {"videos_kwargs": {"num_frames": None}}, False),
    ],
)
def test_embedding_gemma2_effective_num_frames(
    configured: dict[str, object], request_kwargs: dict[str, object], invalid: bool
):
    processor = _embedding_gemma2_processor(configured)
    inputs = _embedding_gemma2_video_inputs(
        processor, request_kwargs, do_sample_frames=False
    )

    if invalid:
        with pytest.raises(ValueError, match="does not accept num_frames"):
            processor.apply(inputs, TimingContext(enabled=False))
    else:
        (video,) = processor.apply(inputs, TimingContext(enabled=False))["mm_kwargs"][
            "video"
        ]
        assert video is not None
        assert video.get_data()["pixel_values_videos"].shape[0] == 2


@pytest.mark.parametrize(
    ("configured", "kwargs"),
    [
        (False, {"fps": 2.0, "num_frames": -1}),
        (True, {"videos_kwargs": {"fps": 2.0, "num_frames": -1.0}}),
        (False, {"videos_kwargs": {"fps": 2.0, "num_frames": None}}),
    ],
)
def test_embedding_gemma2_ignores_num_frames_sentinel(
    configured: bool, kwargs: dict[str, object]
):
    processor = _embedding_gemma2_processor(kwargs if configured else None)
    inputs = _embedding_gemma2_video_inputs(
        processor, {} if configured else kwargs, do_sample_frames=True
    )

    (video,) = processor.apply(inputs, TimingContext(enabled=False))["mm_kwargs"][
        "video"
    ]
    assert video is not None
    pixels = video.get_data()["pixel_values_videos"]
    assert pixels.shape[0] == 2

    baseline = _embedding_gemma2_processor({"fps": 2.0} if configured else None)
    baseline_inputs = _embedding_gemma2_video_inputs(
        baseline, {} if configured else {"fps": 2.0}, do_sample_frames=True
    )
    (baseline_video,) = baseline.apply(baseline_inputs, TimingContext(enabled=False))[
        "mm_kwargs"
    ]["video"]
    assert baseline_video is not None
    torch.testing.assert_close(
        pixels, baseline_video.get_data()["pixel_values_videos"], rtol=0, atol=0
    )


def test_embedding_gemma2_num_frames_multiple_videos():
    ctx = build_model_context(
        EMBEDDING_GEMMA2,
        limit_mm_per_prompt={"image": 0, "audio": 0, "video": 2},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    frames = np.zeros((2, 96, 96, 3), dtype=np.uint8)
    metadata = {
        "fps": 2.0,
        "duration": 1.0,
        "total_num_frames": 2,
        "frames_indices": [0, 1],
        "video_backend": "opencv",
    }
    kwargs = {"videos_kwargs": {"fps": 1.0, "num_frames": -1}}
    inputs = ProcessorInputs(
        prompt=processor.info.get_tokenizer().encode(
            "<|video|><|video|>", add_special_tokens=False
        ),
        mm_data_items=processor.info.parse_mm_data(
            {
                "video": [
                    (frames, {**metadata, "do_sample_frames": False}),
                    (frames, metadata),
                ]
            }
        ),
        hf_processor_mm_kwargs=kwargs,
    )

    first, second = processor.apply(inputs, TimingContext(enabled=False))["mm_kwargs"][
        "video"
    ]
    assert first is not None and second is not None
    assert first.get_data()["pixel_values_videos"].shape[0] == 2
    assert second.get_data()["pixel_values_videos"].shape[0] == 1
    assert kwargs == {"videos_kwargs": {"fps": 1.0, "num_frames": -1}}


def test_embedding_gemma2_num_frames_sentinel_with_cached_video_and_image():
    kwargs = {"videos_kwargs": {"num_frames": -1.0}}
    ctx = build_model_context(
        EMBEDDING_GEMMA2,
        mm_processor_kwargs=kwargs,
        mm_processor_cache_gb=1,
        limit_mm_per_prompt={"image": 1, "audio": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    frames = np.zeros((2, 96, 96, 3), dtype=np.uint8)
    metadata = {
        "fps": 2.0,
        "duration": 1.0,
        "total_num_frames": 2,
        "frames_indices": [0, 1],
        "do_sample_frames": False,
    }
    cache = MultiModalProcessorOnlyCache(ctx.model_config)
    video_inputs = ProcessorInputs(
        prompt=processor.info.get_tokenizer().encode(
            "<|video|>", add_special_tokens=False
        ),
        mm_data_items=processor.info.parse_mm_data({"video": [(frames, metadata)]}),
        hf_processor_mm_kwargs={},
        cache=cache,
    )
    video_outputs = processor.apply(video_inputs, TimingContext(enabled=False))
    assert cache.is_cached(video_outputs["mm_hashes"]["video"]) == [True]
    inputs = ProcessorInputs(
        prompt=processor.info.get_tokenizer().encode(
            "<|video|><|image|>", add_special_tokens=False
        ),
        mm_data_items=processor.info.parse_mm_data(
            {"video": [(frames, metadata)], "image": [PILImage.new("RGB", (96, 96))]}
        ),
        hf_processor_mm_kwargs={},
        cache=cache,
    )

    outputs = processor.apply(inputs, TimingContext(enabled=False))["mm_kwargs"]
    assert len(outputs["image"]) == len(outputs["video"]) == 1
    assert kwargs == {"videos_kwargs": {"num_frames": -1.0}}


def _embedding_gemma2_video_budget(
    mm_processor_kwargs: dict[str, object] | None,
    video_media_io_kwargs: dict[str, object] | None = None,
) -> int:
    processor = _embedding_gemma2_processor(mm_processor_kwargs, video_media_io_kwargs)
    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=processor.info.ctx.model_config.max_model_len,
        mm_counts={"video": 1},
    )
    assert tokens is not None
    return tokens["video"]


@pytest.mark.parametrize("configured", [True, False])
def test_embedding_gemma2_video_placeholder_reads_scoped_add_timestamps(
    configured: bool,
):
    num_frames = 4
    frames = np.zeros((num_frames, 96, 96, 3), dtype=np.uint8)
    metadata = {
        "fps": 1.0,
        "duration": float(num_frames),
        "total_num_frames": num_frames,
        "frames_indices": list(range(num_frames)),
        "video_backend": "opencv",
        "do_sample_frames": True,
    }

    def placeholder_len(mm_processor_kwargs: dict[str, object]) -> int:
        ctx = build_model_context(
            EMBEDDING_GEMMA2,
            mm_processor_kwargs=mm_processor_kwargs if configured else None,
            limit_mm_per_prompt={"image": 0, "audio": 0, "video": 1},
        )
        processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
        inputs = ProcessorInputs(
            prompt=processor.info.get_tokenizer().encode(
                "<|video|>", add_special_tokens=False
            ),
            mm_data_items=processor.info.parse_mm_data({"video": [(frames, metadata)]}),
            hf_processor_mm_kwargs={} if configured else mm_processor_kwargs,
        )
        outputs = processor.apply(inputs, TimingContext(enabled=False))
        return outputs["mm_placeholders"]["video"][0].length

    flat = placeholder_len({"add_timestamps": True})
    scoped = placeholder_len({"videos_kwargs": {"add_timestamps": True}})

    assert flat > placeholder_len({})
    assert scoped == flat


@pytest.mark.parametrize(
    ("model_id", "max_model_len"),
    [
        ("zai-org/GLM-4.1V-9B-Thinking", 16384),
        ("ATH-MaaS/Ovis2.5-2B", 32768),
        ("OpenGVLab/InternVL3-1B", 16384),
        ("internlm/Intern-S1", 16384),
        ("baidu/ERNIE-4.5-VL-28B-A3B-PT", 32768),
    ],
)
def test_video_budget_matches_profiled_video(model_id: str, max_model_len: int):
    ctx = build_model_context(
        model_id,
        model_config_kwargs={"max_model_len": max_model_len},
        limit_mm_per_prompt={"image": 1, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    budget = get_mm_max_toks_per_item(processor, {"image": 1, "video": 1}, None)
    dummy = processor.get_dummy_mm_inputs({"video": 1})
    num_embeds = sum(p.get_num_embeds() for p in dummy["mm_placeholders"]["video"])

    assert budget["video"] == num_embeds


@pytest.mark.parametrize(
    ("model_id", "max_model_len"),
    [("baidu/ERNIE-4.5-VL-28B-A3B-PT", 16384)],
)
def test_video_budget_ignores_image_count(model_id: str, max_model_len: int):
    ctx = build_model_context(
        model_id,
        model_config_kwargs={"max_model_len": max_model_len},
        limit_mm_per_prompt={"image": 1, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    with_image = get_mm_max_toks_per_item(processor, {"image": 1, "video": 1}, None)
    video_only = get_mm_max_toks_per_item(processor, {"video": 1}, None)

    assert with_image["video"] == video_only["video"]


ERNIE = "baidu/ERNIE-4.5-VL-28B-A3B-PT"


def _video_embeds(outputs) -> int:
    return sum(p.get_num_embeds() for p in outputs["mm_placeholders"]["video"])


@pytest.mark.parametrize(
    ("hint_width", "hint_height", "width", "height", "mm_processor_kwargs"),
    [
        (1288, 728, 1288, 728, None),
        (728, 1288, 728, 1288, None),
        (1288, None, 1288, 728, None),
        (None, 1288, 728, 1288, None),
        (1920, None, 1288, 728, None),
        (1920, 1080, 1288, 728, None),
        (896, None, 896, 448, {"video_min_pixels": 401408, "video_max_pixels": 401408}),
    ],
)
def test_ernie45_vl_dummy_video_follows_size_hint(
    hint_width: int | None,
    hint_height: int | None,
    width: int,
    height: int,
    mm_processor_kwargs: dict | None,
):
    hint = {"count": 1, "num_frames": 2, "width": hint_width, "height": hint_height}
    ctx = build_model_context(
        ERNIE,
        model_config_kwargs={"max_model_len": 32768},
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={
            "image": 1,
            "video": {k: v for k, v in hint.items() if v is not None},
        },
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    frames = np.zeros((2, height, width, 3), dtype=np.uint8)
    metadata = {
        "fps": 2.0,
        "duration": 1.0,
        "total_num_frames": 2,
        "frames_indices": [0, 1],
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    inputs = ProcessorInputs(
        prompt=processor.info.get_tokenizer().encode("<|video@placeholder|>"),
        mm_data_items=processor.info.parse_mm_data({"video": [(frames, metadata)]}),
    )
    real = processor.apply(inputs, TimingContext(enabled=False))
    dummy = processor.get_dummy_mm_inputs({"video": 1})

    assert _video_embeds(dummy) == _video_embeds(real)


def test_ernie45_vl_video_budget_ignores_image_pixel_limit():
    ctx = build_model_context(
        ERNIE,
        model_config_kwargs={"max_model_len": 2048},
        mm_processor_kwargs={"max_pixels": 153664},
        limit_mm_per_prompt={"image": 1, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    budget = get_mm_max_toks_per_item(processor, {"image": 1, "video": 1}, None)
    dummy = processor.get_dummy_mm_inputs({"video": 1})

    assert budget["video"] == _video_embeds(dummy)
