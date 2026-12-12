# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import numpy as np
import pytest
from transformers import AutoConfig, AutoProcessor

from vllm import envs
from vllm.config import ModelConfig, SchedulerConfig, VllmConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.processing.context import TimingContext
from vllm.multimodal.processing.inputs import ProcessorInputs

from ...utils import build_model_context

MODEL_ID = "google/embeddinggemma-2"


@pytest.mark.parametrize(
    "mm_processor_kwargs",
    [{"max_soft_tokens": 280}, {"videos_kwargs": {"max_soft_tokens": 280}}],
)
def test_video_budget_reads_configured_max_soft_tokens(
    mm_processor_kwargs: dict[str, object],
):
    ctx = build_model_context(
        MODEL_ID,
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


def test_video_budget_covers_loader_frames():
    assert _video_budget({"videos_kwargs": {"max_frames": 1}}) == _video_budget(None)


@pytest.mark.parametrize(
    ("checkpoint_max_frames", "mm_processor_kwargs"),
    [(64, {"videos_kwargs": {"max_frames": 8}}), (160, None)],
)
def test_video_budget_reads_checkpoint_frame_limit(
    tmp_path: Path,
    checkpoint_max_frames: int,
    mm_processor_kwargs: dict[str, object] | None,
):
    hf_processor = AutoProcessor.from_pretrained(MODEL_ID)
    hf_processor.video_processor.max_frames = checkpoint_max_frames
    hf_processor.save_pretrained(tmp_path)
    AutoConfig.from_pretrained(MODEL_ID).save_pretrained(tmp_path)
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


def test_video_budget_covers_processor_frames():
    loader_cap = {"max_frames": 8}

    assert _video_budget(None, loader_cap) == _video_budget(None)
    assert _video_budget({"max_frames": 8}, loader_cap) < _video_budget(None)


@pytest.mark.parametrize(
    "mm_processor_kwargs",
    [
        {"videos_kwargs": {"max_frames": 256}},
        {"videos_kwargs": {"max_soft_tokens": 280}},
    ],
)
def test_video_budget_fits_unchunked_step_at_context(
    mm_processor_kwargs: dict[str, object],
):
    ctx = build_model_context(
        MODEL_ID,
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
def test_dummy_video_fills_video_budget(
    mm_processor_kwargs: dict[str, object] | None,
    video_media_io_kwargs: dict[str, object] | None,
):
    processor = _processor(mm_processor_kwargs, video_media_io_kwargs)
    dummy = processor.get_dummy_mm_inputs({"video": 1})

    assert dummy["mm_placeholders"]["video"][0].length == _video_budget(
        mm_processor_kwargs, video_media_io_kwargs
    )


@pytest.mark.parametrize(
    ("max_model_len", "max_preprocessing_bytes", "num_frames"),
    [(2048, None, 14), (None, 40_000_000, 20)],
)
def test_dummy_video_stays_within_context_and_preprocessing_limit(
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
        MODEL_ID,
        mm_processor_kwargs={"videos_kwargs": {"max_frames": 128}},
        model_config_kwargs={"max_model_len": max_model_len} if max_model_len else None,
        limit_mm_per_prompt={"image": 0, "audio": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    dummy = processor.get_dummy_mm_inputs({"video": 1})

    assert dummy["mm_kwargs"].get_data()["pixel_values_videos"].shape[0] == num_frames


def _processor(
    mm_processor_kwargs: dict[str, object] | None,
    video_media_io_kwargs: dict[str, object] | None = None,
):
    ctx = build_model_context(
        MODEL_ID,
        model_config_kwargs=(
            {"media_io_kwargs": {"video": video_media_io_kwargs}}
            if video_media_io_kwargs
            else None
        ),
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={"image": 0, "audio": 0, "video": 1},
    )
    return MULTIMODAL_REGISTRY.create_processor(ctx.model_config)


def _video_budget(
    mm_processor_kwargs: dict[str, object] | None,
    video_media_io_kwargs: dict[str, object] | None = None,
) -> int:
    processor = _processor(mm_processor_kwargs, video_media_io_kwargs)
    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=processor.info.ctx.model_config.max_model_len,
        mm_counts={"video": 1},
    )
    assert tokens is not None
    return tokens["video"]


@pytest.mark.parametrize("configured", [True, False])
def test_video_placeholder_reads_scoped_add_timestamps(configured: bool):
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
            MODEL_ID,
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
