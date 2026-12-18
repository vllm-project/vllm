# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.config import SchedulerConfig
from vllm.config.multimodal import ImageDummyOptions
from vllm.model_executor.models.kimi_vl import (
    KimiVLDummyInputsBuilder,
    KimiVLProcessingInfo,
)
from vllm.v1.core.encoder_cache_manager import compute_mm_encoder_budget


def _make_info(in_token_limit, patch_size=14, merge_kernel_size=(2, 2)):
    image_processor = SimpleNamespace(
        patch_size=patch_size,
        merge_kernel_size=merge_kernel_size,
        in_token_limit=in_token_limit,
    )
    processor = SimpleNamespace(
        image_processor=image_processor, image_token="<|media_pad|>"
    )
    return KimiVLProcessingInfo(SimpleNamespace(get_hf_processor=lambda: processor))


def _dummy_size(info, **options):
    data = KimiVLDummyInputsBuilder(info).get_dummy_mm_data(8192, {"image": 1}, options)
    (image,) = data["image"]
    return image.size


@pytest.mark.parametrize(
    "limit,kernel,expected",
    [
        pytest.param(16384, (2, 2), 4464, id="thinking-2506"),
        pytest.param(4096, (2, 2), 1338, id="instruct"),
        (16384, (2, 4), 2340),
        (16384, (4, 2), 2340),
        (200000, (2, 2), 50635),
        (300000, (2, 2), 65025),
    ],
)
def test_dummy_image_token_ceiling(limit, kernel, expected):
    """Profile the padded maximum, including rectangular merge kernels."""
    info = _make_info(limit, merge_kernel_size=kernel)
    width, height = _dummy_size(info)
    assert info.get_num_image_tokens(image_width=width, image_height=height) == expected
    assert (width, height) == info.get_image_size_with_most_features()
    assert max(width, height) // 14 < 512
    scale = min(1, (limit / ((width // 14) * (height // 14))) ** 0.5)
    for pixels, merge in zip((height, width), kernel):
        resized = int(pixels * scale)
        assert resized // 14 < 512
        assert (resized + 14 * merge - 1) // (14 * merge) * merge < 512


@pytest.mark.parametrize(
    "limit,examples",
    [
        (
            16384,
            [
                (1920, 1080, 2691),
                (1792, 1792, 4096),
                (4000, 1000, 4257),
                (7083, 489, 4464),
            ],
        ),
        (
            4096,
            [
                (1024, 1024, 1089),
                (1920, 1080, 1032),
                (4000, 1000, 1105),
                (6747, 153, 1338),
            ],
        ),
    ],
)
def test_dummy_covers_real_images(limit, examples):
    """Padding can give wide images more tokens than a square at the limit."""
    info = _make_info(limit)
    width, height = _dummy_size(info)
    ceiling = info.get_num_image_tokens(image_width=width, image_height=height)
    for w, h, expected in examples:
        assert info.get_num_image_tokens(image_width=w, image_height=h) == expected
        assert expected <= ceiling


def test_encoder_cache_budget_raised_for_thinking_2506():
    info = _make_info(16384)
    width, height = _dummy_size(info)
    tokens = info.get_num_image_tokens(image_width=width, image_height=height)
    scheduler = SchedulerConfig(
        max_model_len=8192,
        max_num_batched_tokens=2048,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
    )
    _, cache = compute_mm_encoder_budget(scheduler, {"image": tokens})
    assert cache == 4464
    for w, h in [(1920, 1080), (4000, 1000)]:
        assert cache >= info.get_num_image_tokens(image_width=w, image_height=h)


def test_dummy_image_size_override():
    options = ImageDummyOptions(width=512, height=256)
    assert _dummy_size(_make_info(16384), image=options) == (512, 256)
