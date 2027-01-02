# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests of the Cosmos4 multimodal processor: prompt layout and media sizing."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from vllm import envs
from vllm.config import ModelConfig, ParallelConfig
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.models import cosmos4_media_policy as media_policy
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache

from ...cosmos4_utils import AUDIO_TOKENS, make_cosmos4_vlm_checkpoint
from .test_common import _assert_inputs_equal

IMAGE_PROMPT = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO_PROMPT = "<|vision_start|><|video_pad|><|vision_end|>"
AUDIO_PROMPT = "".join(AUDIO_TOKENS)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_cosmos4_vlm_checkpoint(tmp_path_factory.mktemp("cosmos4"))


def _processor(checkpoint: Path, **limits: int):
    model_config = ModelConfig(
        str(checkpoint),
        limit_mm_per_prompt=limits,
        mm_processor_cache_gb=0.1,
        seed=0,
    )
    return MULTIMODAL_REGISTRY.create_processor(model_config)


def _ids(processor, *names: str) -> list[int]:
    return processor.info.get_tokenizer().convert_tokens_to_ids(list(names))


def _process(
    processor, prompt: str, mm_data: dict[str, Any], *, cache=None, **kwargs: Any
) -> list[int]:
    processed = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs=kwargs,
        cache=cache,
    )
    return list(processed["prompt_token_ids"])


def _video(seconds: float, fps: float, height: int, width: int):
    frames = round(seconds * fps)
    metadata = {
        "fps": fps,
        "duration": seconds,
        "total_num_frames": frames,
        "frames_indices": list(range(frames)),
        "video_backend": "opencv",
    }
    return np.zeros((frames, height, width, 3), dtype=np.uint8), metadata


def test_supported_modalities_follow_the_audio_section(
    checkpoint: Path, tmp_path: Path
) -> None:
    with_audio = _processor(checkpoint, image=1, video=1, audio=1)
    assert set(with_audio.info.get_supported_mm_limits()) == {"image", "video", "audio"}
    without = _processor(make_cosmos4_vlm_checkpoint(tmp_path, audio=False))
    assert set(without.info.get_supported_mm_limits()) == {"image", "video"}


def test_pipeline_parallelism_is_rejected(checkpoint: Path) -> None:
    config = ModelConfig(str(checkpoint))
    assert not config.is_pp_supported
    with pytest.raises(NotImplementedError, match="Pipeline parallelism"):
        config.verify_with_parallel_config(
            ParallelConfig(pipeline_parallel_size=2, distributed_executor_backend="mp")
        )


@pytest.mark.parametrize("method", ["evs", "vidcom2"])
def test_pruning_is_rejected_before_serving(
    checkpoint: Path, vllm_runner, method: str
) -> None:
    with pytest.raises(ValueError, match=f"Video pruning method '{method}'"):
        vllm_runner(
            str(checkpoint), video_pruning_method=method, video_pruning_rate=0.5
        )


def test_image_is_one_block_of_pads_between_vision_markers(checkpoint: Path) -> None:
    processor = _processor(checkpoint, image=1)
    start, pad, end = _ids(
        processor, "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"
    )
    ids = _process(processor, IMAGE_PROMPT, {"image": [Image.new("RGB", (448, 320))]})
    # 448 x 320 pixels at 32 pixels per token: a 14 x 10 grid.
    assert ids == [start] + [pad] * 140 + [end]


def test_image_size_is_independent_of_other_images(checkpoint: Path) -> None:
    processor = _processor(checkpoint, image=2)
    large = Image.new("RGB", (2304, 2304))
    alone = _process(processor, IMAGE_PROMPT, {"image": [large]})
    together = _process(processor, IMAGE_PROMPT * 2, {"image": [large, large]})
    assert together == alone * 2


def test_request_size_settings_override_checkpoint(checkpoint: Path) -> None:
    processor = _processor(checkpoint, image=1)
    (pad,) = _ids(processor, "<|image_pad|>")
    large = Image.new("RGB", (4096, 4096))
    ids = _process(
        processor, IMAGE_PROMPT, {"image": [large]}, max_pixels=256 * 32 * 32
    )
    assert ids.count(pad) == 256


def test_video_is_a_timestamped_block_per_temporal_patch(checkpoint: Path) -> None:
    processor = _processor(checkpoint, video=1)
    start, pad, end = _ids(
        processor, "<|vision_start|>", "<|video_pad|>", "<|vision_end|>"
    )
    # Sample at the saved processor rate, with two frames per temporal patch.
    frames, meta = _video(6.0, 24.0, 256, 320)
    meta["do_sample_frames"] = True
    ids = _process(processor, VIDEO_PROMPT, {"video": [(frames, meta)]})
    assert ids.count(start) == ids.count(end) == 6
    blocks = "".join(
        "p" if t == pad else "s" if t == start else "e" if t == end else "t"
        for t in ids
    )
    patches = blocks.split("e")[:-1]
    # Each patch: timestamp text, the start marker, then its 8 x 10 grid of pads.
    assert all(
        patch.endswith("s" + "p" * 80) and patch.startswith("t") for patch in patches
    )
    assert ids[-1] == end  # no outer markers around the blocks
    tokenizer = processor.info.get_tokenizer()
    first_timestamp = tokenizer.decode(ids[: ids.index(start)])
    assert first_timestamp.startswith("<") and first_timestamp.endswith("seconds>")


def test_preselected_video_uses_requested_timeline(checkpoint: Path) -> None:
    processor = _processor(checkpoint, video=2)
    clip = _video(2, 4, 256, 320)
    options = {"do_sample_frames": False}
    original = _process(processor, VIDEO_PROMPT, {"video": [clip]}, **options)
    adjusted = _process(processor, VIDEO_PROMPT, {"video": [clip]}, fps=2, **options)
    expected = _process(
        processor, VIDEO_PROMPT, {"video": [_video(4, 2, 256, 320)]}, **options
    )
    assert adjusted == expected and adjusted != original
    assert clip[1]["fps"] == 4
    pair = _process(
        processor, VIDEO_PROMPT * 2, {"video": [clip, clip]}, fps=2, **options
    )
    assert pair == original * 2


def test_multi_video_partial_cache_hit_keeps_encoded_rates(checkpoint: Path) -> None:
    processor = _processor(checkpoint, video=2)
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    first, second, third = [_video(2, fps, 128, 128) for fps in (4, 6, 8)]
    options = {"videos_kwargs": {"do_sample_frames": False, "fps": 2}}
    prompt = VIDEO_PROMPT * 2
    _process(processor, prompt, {"video": [first, second]}, cache=cache, **options)
    _process(processor, VIDEO_PROMPT, {"video": [third]}, cache=cache, **options)
    clips = {"video": [first, third]}
    expected = _process(processor, prompt, clips, do_sample_frames=False)
    assert _process(processor, prompt, clips, cache=cache, **options) == expected


def test_preselected_video_rejects_sparse_frames(checkpoint: Path) -> None:
    processor = _processor(checkpoint, video=1)
    frames, meta = _video(2, 4, 256, 320)
    meta["frames_indices"] = [0, 2, 4, 6]
    with pytest.raises(ValueError, match="all frames"):
        _process(
            processor,
            VIDEO_PROMPT,
            {"video": [(frames[::2], meta)]},
            fps=2,
            do_sample_frames=False,
        )


@pytest.mark.parametrize(
    ("seconds", "sampling_rate"), [(3.0, 16000), (7.3, 16000), (2.5, 44100)]
)
def test_audio_has_13_tokens_per_second(
    checkpoint: Path, seconds: float, sampling_rate: int
) -> None:
    processor = _processor(checkpoint, audio=1)
    start, pad, end = _ids(processor, *AUDIO_TOKENS)
    samples = np.zeros(round(seconds * sampling_rate), dtype=np.float32)
    items = processor.info.parse_mm_data({"audio": [(samples, sampling_rate)]})
    processed = processor(AUDIO_PROMPT, mm_items=items)
    mel_frames = round(seconds * 16000) // media_policy.AUDIO_HOP_LENGTH
    expected = media_policy.audio_token_length(mel_frames)
    assert list(processed["prompt_token_ids"]) == [start] + [pad] * expected + [end]
    assert expected == pytest.approx(13 * seconds, abs=1)
    data = processed["mm_kwargs"].get_data(device="meta")
    assert data["audio_features"].is_meta
    assert data["audio_feature_lengths"].tolist() == [mel_frames]
    assert data["audio_token_lengths"].tolist() == [expected]


@pytest.mark.parametrize("samples", [16000, 16001])
@pytest.mark.parametrize("cached_index", [0, 1])
def test_audio_features_and_prompt_are_cache_independent(
    checkpoint: Path, samples: int, cached_index: int
) -> None:
    processor = _processor(checkpoint, audio=2)
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    clips = [np.ones(samples, dtype=np.float32), np.zeros(32000, dtype=np.float32)]
    items = processor.info.parse_mm_data({"audio": clips})
    expected = processor(AUDIO_PROMPT * 2, mm_items=items)
    _process(processor, AUDIO_PROMPT, {"audio": [clips[cached_index]]}, cache=cache)
    actual = processor(AUDIO_PROMPT * 2, mm_items=items, cache=cache)
    _assert_inputs_equal(expected, actual)


def test_audio_budget_includes_cached_clips(checkpoint: Path, monkeypatch) -> None:
    budget = "VLLM_MAX_MEDIA_PREPROCESSING_BYTES"
    monkeypatch.delitem(vars(envs), budget, raising=False)
    processor = _processor(checkpoint, audio=2)
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    clip = np.zeros(16000, dtype=np.float32)
    items = processor.info.parse_mm_data({"audio": [clip]})
    uuids = {"audio": ["clip"]}
    monkeypatch.setenv(budget, "850000")
    first = processor(AUDIO_PROMPT, items, mm_uuid_items=uuids, cache=cache)
    cached = processor.info.parse_mm_data({"audio": [None]})
    pair = processor.info.parse_mm_data({"audio": [None, clip]})
    with pytest.raises(VLLMValidationError, match=budget):
        processor(
            AUDIO_PROMPT * 2,
            pair,
            mm_uuid_items={"audio": ["clip", "new"]},
            cache=cache,
        )
    monkeypatch.setenv(budget, "500000")
    for data, active_cache in ((items, None), (cached, cache)):
        with pytest.raises(VLLMValidationError, match=budget):
            processor(AUDIO_PROMPT, data, mm_uuid_items=uuids, cache=active_cache)
    monkeypatch.setenv(budget, "0")
    reused = processor(AUDIO_PROMPT, cached, mm_uuid_items=uuids, cache=cache)
    _assert_inputs_equal(first, reused)


def test_audio_clip_too_short_for_stft(checkpoint: Path) -> None:
    processor = _processor(checkpoint, audio=1)
    clip = np.zeros(media_policy.AUDIO_FFT_SIZE // 2, dtype=np.float32)
    with pytest.raises(VLLMValidationError, match="too short"):
        _process(processor, AUDIO_PROMPT, {"audio": [clip]})


def test_image_video_and_audio_keep_their_order(checkpoint: Path) -> None:
    processor = _processor(checkpoint, image=1, video=1, audio=1)
    image_pad, video_pad, audio_pad = _ids(
        processor, "<|image_pad|>", "<|video_pad|>", AUDIO_TOKENS[1]
    )
    ids = _process(
        processor,
        "A" + IMAGE_PROMPT + "B" + VIDEO_PROMPT + AUDIO_PROMPT + "C",
        {
            "image": [Image.new("RGB", (224, 224))],
            "video": [_video(2.0, 8.0, 256, 256)],
            "audio": [(np.zeros(16000, dtype=np.float32), 16000)],
        },
    )
    # The 224 x 224 image is scaled up to the processor's minimum of 256 x 256.
    assert ids.count(image_pad) == 64 and ids.count(audio_pad) == 13
    # The loader supplied 16 frames without requesting a second sampling pass.
    assert ids.count(video_pad) == 8 * 64
    last = lambda token: len(ids) - 1 - ids[::-1].index(token)
    assert (
        last(image_pad) < ids.index(video_pad) < last(video_pad) < ids.index(audio_pad)
    )
