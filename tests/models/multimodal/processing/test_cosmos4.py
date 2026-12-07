# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests of the Cosmos4 multimodal processor: prompt layout and media sizing."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from vllm.config import ModelConfig
from vllm.model_executor.models import cosmos4_media_policy as media_policy
from vllm.multimodal import MULTIMODAL_REGISTRY

from ...cosmos4_utils import AUDIO_TOKENS, make_cosmos4_vlm_checkpoint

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
        mm_processor_cache_gb=0,
        seed=0,
    )
    return MULTIMODAL_REGISTRY.create_processor(model_config)


def _ids(processor, *names: str) -> list[int]:
    return processor.info.get_tokenizer().convert_tokens_to_ids(list(names))


def _process(
    processor, prompt: str, mm_data: dict[str, Any], **kwargs: Any
) -> list[int]:
    processed = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs=kwargs,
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


def test_image_is_one_block_of_pads_between_vision_markers(checkpoint: Path) -> None:
    processor = _processor(checkpoint, image=1)
    start, pad, end = _ids(processor, "<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
    ids = _process(processor, IMAGE_PROMPT, {"image": [Image.new("RGB", (448, 320))]})
    # 448 x 320 pixels at 32 pixels per token: a 14 x 10 grid.
    assert ids == [start] + [pad] * 140 + [end]


def test_images_of_a_request_share_one_token_budget(checkpoint: Path) -> None:
    processor = _processor(checkpoint, image=3)
    (pad,) = _ids(processor, "<|image_pad|>")
    large = Image.new("RGB", (4096, 4096))
    alone = _process(processor, IMAGE_PROMPT, {"image": [large]}).count(pad)
    together = _process(processor, IMAGE_PROMPT * 3, {"image": [large] * 3}).count(pad)
    assert alone == 90 * 90  # the largest square grid within 8,192 tokens
    assert together <= media_policy.IMAGE_TOKEN_BUDGET
    assert together // 3 < alone // 2


def test_request_size_settings_replace_the_budget(checkpoint: Path) -> None:
    processor = _processor(checkpoint, image=1)
    (pad,) = _ids(processor, "<|image_pad|>")
    large = Image.new("RGB", (4096, 4096))
    ids = _process(processor, IMAGE_PROMPT, {"image": [large]}, max_pixels=256 * 32 * 32)
    assert ids.count(pad) == 256


def test_video_is_a_timestamped_block_per_temporal_patch(checkpoint: Path) -> None:
    processor = _processor(checkpoint, video=1)
    start, pad, end = _ids(processor, "<|vision_start|>", "<|video_pad|>", "<|vision_end|>")
    # 6 s at 24 fps: 24 frames at 4 fps, 12 temporal patches of 2 frames.
    ids = _process(processor, VIDEO_PROMPT, {"video": [_video(6.0, 24.0, 256, 320)]})
    assert ids.count(start) == ids.count(end) == 12
    blocks = "".join("p" if t == pad else "s" if t == start else "e" if t == end else "t" for t in ids)
    patches = blocks.split("e")[:-1]
    # Each patch: timestamp text, the start marker, then its 8 x 10 grid of pads.
    assert all(patch.endswith("s" + "p" * 80) and patch.startswith("t") for patch in patches)
    assert ids[-1] == end  # no outer markers around the blocks
    tokenizer = processor.info.get_tokenizer()
    first_timestamp = tokenizer.decode(ids[: ids.index(start)])
    assert first_timestamp.startswith("<") and first_timestamp.endswith("seconds>")


def test_videos_of_a_request_share_the_budget_by_duration(checkpoint: Path) -> None:
    processor = _processor(checkpoint, video=2)
    (pad,) = _ids(processor, "<|video_pad|>")
    short, long = _video(10.0, 8.0, 720, 1280), _video(30.0, 8.0, 720, 1280)
    ids = _process(processor, VIDEO_PROMPT * 2, {"video": [short, long]})
    assert ids.count(pad) <= media_policy.VIDEO_TOKEN_BUDGET
    alone = _process(processor, VIDEO_PROMPT, {"video": [short]}).count(pad)
    assert alone <= media_policy.VIDEO_TOKEN_BUDGET
    # The short video alone gets the whole budget, more than its quarter share.
    assert alone > media_policy.VIDEO_TOKEN_BUDGET // 4


@pytest.mark.parametrize(("seconds", "sampling_rate"), [(3.0, 16000), (7.3, 16000), (2.5, 44100)])
def test_audio_has_13_tokens_per_second(
    checkpoint: Path, seconds: float, sampling_rate: int
) -> None:
    processor = _processor(checkpoint, audio=1)
    start, pad, end = _ids(processor, *AUDIO_TOKENS)
    samples = np.zeros(round(seconds * sampling_rate), dtype=np.float32)
    ids = _process(processor, AUDIO_PROMPT, {"audio": [(samples, sampling_rate)]})
    mel_frames = round(seconds * 16000) // media_policy.AUDIO_HOP_LENGTH
    expected = media_policy.audio_token_length(mel_frames)
    assert ids == [start] + [pad] * expected + [end]
    assert expected == pytest.approx(13 * seconds, abs=1)


def test_image_video_and_audio_keep_their_order(checkpoint: Path) -> None:
    processor = _processor(checkpoint, image=1, video=1, audio=1)
    image_pad, video_pad, audio_pad = _ids(processor, "<|image_pad|>", "<|video_pad|>", AUDIO_TOKENS[1])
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
    assert ids.count(video_pad) == 4 * 64  # 8 frames -> 4 patches of an 8 x 8 grid
    last = lambda token: len(ids) - 1 - ids[::-1].index(token)
    assert last(image_pad) < ids.index(video_pad) < last(video_pad) < ids.index(audio_pad)
