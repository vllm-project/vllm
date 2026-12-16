# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MiniMax-M3 VL preprocessing (sglang-aligned size spec).

These exercise the vendored processor directly (no checkpoint / GPU needed) and
pin the `compute_aligned_size` / `resolve_max_long_side_pixel` contract
against the sglang reference algorithm
(`python/sglang/srt/multimodal/processors/minimax_m3_vl.py`).

The processor-level tests at the end build a checkpoint-free model directory so
they can go through the full multimodal processor, including the processor
cache.
"""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from transformers import MiniMaxM3VLConfig, TokenizersBackend
from transformers.video_utils import VideoMetadata

from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache.base import MultiModalProcessorOnlyCache
from vllm.transformers_utils.processors.minimax_m3 import (
    MIN_SHORT_SIDE_PIXEL,
    MiniMaxM3VLImageProcessor,
    MiniMaxM3VLVideoProcessor,
    MiniMaxVLProcessor,
    compute_aligned_size,
    resolve_max_long_side_pixel,
)

FACTOR = 28  # patch_size * merge_size
PATCH_SIZE = 14
MERGE2 = 2**2  # merge_size ** 2

# detail -> max_long_side_pixel, per the size spec.
IMAGE_DETAIL_CAPS = {"low": 672, "auto": 2016, "high": 3584}
VIDEO_DETAIL_CAPS = {"low": 504, "auto": 672, "high": 2188}


def _merged_tokens(grid_thw) -> int:
    return int(grid_thw.prod()) // MERGE2


# --------------------------------------------------------------------------- #
# compute_aligned_size: floor layers / ceil-align / long-side cap
# --------------------------------------------------------------------------- #
def test_compute_aligned_size_enlarges_short_side():
    # (200, 40) hits both floors: area 8000 < 168**2 scales to (376, 76); the
    # short-side floor then scales by 168/76, where ceil(76 * 168/76) = 169
    # (float overshoot) aligns up to 196, and 832 aligns up to 840.
    h, w = compute_aligned_size(200, 40, FACTOR, max_long_side_pixel=1008)
    assert (h, w) == (840, 196)
    assert h % FACTOR == 0 and w % FACTOR == 0


def test_compute_aligned_size_shrinks_over_cap_isotropically():
    # Long side 2048 ceil-aligns to 2072 > cap -> integer aspect-ratio
    # scale-back to (1008, 504), already factor-aligned.
    h, w = compute_aligned_size(2048, 1024, FACTOR, max_long_side_pixel=1008)
    assert (h, w) == (1008, 504)


def test_compute_aligned_size_rejects_extreme_aspect_ratio():
    with pytest.raises(ValueError, match="aspect ratio"):
        compute_aligned_size(20001, 100, FACTOR, max_long_side_pixel=1008)


# --------------------------------------------------------------------------- #
# resolve_max_long_side_pixel: detail tiers and explicit override
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("detail", "expected"),
    [("low", 672), ("auto", 2016), ("high", 3584), (None, 2016)],
)
def test_resolve_max_long_side_pixel_image(detail, expected):
    assert resolve_max_long_side_pixel(detail, None, modality="image") == expected


@pytest.mark.parametrize(
    ("detail", "expected"),
    [("low", 504), ("auto", 672), ("high", 2188), (None, 672)],
)
def test_resolve_max_long_side_pixel_video(detail, expected):
    assert resolve_max_long_side_pixel(detail, None, modality="video") == expected


@pytest.mark.parametrize("modality", ["image", "video"])
def test_resolve_max_long_side_pixel_explicit_overrides_detail(modality):
    assert resolve_max_long_side_pixel("high", 1024, modality=modality) == 1024
    assert resolve_max_long_side_pixel(None, 1024, modality=modality) == 1024


def test_processor_default_caps():
    assert MIN_SHORT_SIDE_PIXEL == 168
    assert MiniMaxM3VLImageProcessor().max_long_side_pixel == 2016
    assert MiniMaxM3VLVideoProcessor().max_long_side_pixel == 672


# --------------------------------------------------------------------------- #
# Image processor end to end: grid/patch-counter consistency and token counts
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def square_image() -> torch.Tensor:
    # 4096x4096 so detail="high" actually reaches the 3584 cap (a 2048x2048
    # image only ceil-aligns to 2072 and never upscales).
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, 255, (3, 4096, 4096), dtype=torch.uint8, generator=g)


@pytest.mark.parametrize("detail", ["low", "auto", "high"])
def test_image_preprocess_grid_matches_patch_counter(detail, square_image):
    proc = MiniMaxM3VLImageProcessor()
    cap = IMAGE_DETAIL_CAPS[detail]

    out = proc.preprocess([square_image], detail=detail, return_tensors="pt")
    grid_thw = out["image_grid_thw"][0]

    patches = proc.get_number_of_image_patches(
        4096, 4096, images_kwargs={"max_long_side_pixel": cap}
    )
    assert int(grid_thw.prod()) == patches

    # Cross-check against compute_aligned_size: the square long side lands
    # exactly on the cap, giving (cap / patch_size) ** 2 patches.
    assert compute_aligned_size(4096, 4096, FACTOR, max_long_side_pixel=cap) == (
        cap,
        cap,
    )
    assert patches == (cap // PATCH_SIZE) ** 2


def test_image_tokens_increase_with_detail(square_image):
    proc = MiniMaxM3VLImageProcessor()
    counts = [
        _merged_tokens(
            proc.preprocess([square_image], detail=detail, return_tensors="pt")[
                "image_grid_thw"
            ][0]
        )
        for detail in ("low", "auto", "high")
    ]
    # (cap / patch_size) ** 2 / merge_size**2 for caps 672 / 2016 / 3584.
    assert counts == [576, 5184, 16384]
    assert counts[0] < counts[1] < counts[2]


def test_image_preprocess_explicit_cap_overrides_detail(square_image):
    proc = MiniMaxM3VLImageProcessor()
    out = proc.preprocess(
        [square_image],
        detail="high",
        max_long_side_pixel=672,
        return_tensors="pt",
    )
    # The explicit cap wins over detail="high" -> same grid as detail="low".
    assert _merged_tokens(out["image_grid_thw"][0]) == 576


# --------------------------------------------------------------------------- #
# Video processor: volumetric (frames * h * w) cap raises unconditionally
# --------------------------------------------------------------------------- #
def test_video_volume_cap_raises_by_default():
    proc = MiniMaxM3VLVideoProcessor()
    # Default cap 672: 700 frames * 672 * 672 = 316,108,800 > 301,056,000.
    # The volumetric cap raises even without any detail/max_long_side_pixel
    # override.
    video = torch.randint(0, 255, (700, 3, 672, 672), dtype=torch.uint8)
    with pytest.raises(ValueError, match="max_total_pixels"):
        proc.preprocess(videos=[video], return_tensors="pt")


# --------------------------------------------------------------------------- #
# Full processor: timestamps and the processor cache
# --------------------------------------------------------------------------- #
def _build_tokenizer():
    special_tokens = [
        "<unk>",
        "]<]image[>[",
        "]<]video[>[",
        "]<]start of image[>[",
        "]<]end of image[>[",
    ]
    backend = Tokenizer(BPE(unk_token="<unk>"))
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = ByteLevelDecoder()
    backend.train_from_iterator(
        ["]<]video[>[Describe this video.", "A short clip."],
        BpeTrainer(
            vocab_size=512,
            special_tokens=special_tokens,
            initial_alphabet=ByteLevel.alphabet(),
        ),
    )
    return TokenizersBackend(
        tokenizer_object=backend,
        unk_token="<unk>",
        additional_special_tokens=special_tokens[1:],
    )


@pytest.mark.parametrize(
    ("fps", "frames_indices", "expected_timestamps"),
    [
        (0.0, [0], False),
        (float("nan"), [0], False),
        (float("inf"), [0], False),
        (2.0, [], False),
        (2.0, [0, 3, 6, 9], True),
    ],
)
def test_vendored_processor_timestamps_require_usable_fps(
    fps, frames_indices, expected_timestamps
):
    tokenizer = _build_tokenizer()
    processor = MiniMaxVLProcessor(
        image_processor=MiniMaxM3VLImageProcessor(),
        tokenizer=tokenizer,
        video_processor=MiniMaxM3VLVideoProcessor(),
    )
    frames = np.zeros((4, 28, 28, 3), dtype=np.uint8)
    metadata = VideoMetadata(
        total_num_frames=4,
        fps=fps,
        frames_indices=frames_indices,
    )
    out = processor(
        text="]<]video[>[",
        videos=[frames],
        video_metadata=[metadata],
        return_tensors="pt",
    )
    text = tokenizer.decode(out["input_ids"][0])
    assert ("seconds" in text) is expected_timestamps


def _build_processor(tmp_path):
    tokenizer = _build_tokenizer()

    MiniMaxM3VLImageProcessor().save_pretrained(tmp_path)
    MiniMaxM3VLVideoProcessor().save_pretrained(tmp_path)
    MiniMaxVLProcessor(
        image_processor=MiniMaxM3VLImageProcessor(),
        tokenizer=tokenizer,
        video_processor=MiniMaxM3VLVideoProcessor(),
    ).save_pretrained(tmp_path)
    MiniMaxM3VLConfig(
        architectures=["MiniMaxM3SparseForConditionalGeneration"],
        text_config={"vocab_size": len(tokenizer), "hidden_size": 8},
        vision_config={"hidden_size": 8},
    ).save_pretrained(tmp_path)

    return MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(
            str(tmp_path),
            max_model_len=4096,
            limit_mm_per_prompt={"image": 1, "video": 1},
        )
    )


def _process(mm_processor, metadata, cache=None):
    frames = np.zeros((4, 28, 28, 3), dtype=np.uint8)
    return mm_processor(
        "]<]video[>[",
        mm_items=mm_processor.info.parse_mm_data({"video": [(frames, metadata)]}),
        cache=cache,
    )


@pytest.mark.parametrize(
    ("fps", "frames_indices", "expected_timestamps"),
    [
        (0.0, [0], False),
        (float("nan"), [0], False),
        (float("inf"), [0], False),
        (2.0, [], False),
        (2.0, [0, 3, 6, 9], True),
    ],
)
def test_video_timestamps_require_usable_fps(
    tmp_path, fps, frames_indices, expected_timestamps
):
    mm_processor = _build_processor(tmp_path)
    metadata = {
        "fps": fps,
        "frames_indices": frames_indices,
        "total_num_frames": 4,
    }

    reference = _process(mm_processor, metadata)
    text = mm_processor.info.get_tokenizer().decode(reference["prompt_token_ids"])
    assert ("seconds" in text) is expected_timestamps

    # A cold cache miss re-parses the frames and restores their metadata, so
    # the prompt updates must make the same decision as the uncached path.
    cache = MultiModalProcessorOnlyCache(mm_processor.info.ctx.model_config)
    cached = _process(mm_processor, metadata, cache)
    assert cached["prompt_token_ids"] == reference["prompt_token_ids"]


def test_video_cache_fps_change_misses_then_hits(tmp_path):
    mm_processor = _build_processor(tmp_path)
    metadata = {
        "fps": 2.0,
        "frames_indices": [0, 3, 6, 9],
        "total_num_frames": 12,
    }
    ref_2fps = _process(mm_processor, metadata)
    ref_4fps = _process(mm_processor, dict(metadata, fps=4.0))
    assert ref_2fps["prompt_token_ids"] != ref_4fps["prompt_token_ids"]
    tokenizer = mm_processor.info.get_tokenizer()
    text_2fps = tokenizer.decode(ref_2fps["prompt_token_ids"])
    text_4fps = tokenizer.decode(ref_4fps["prompt_token_ids"])
    assert "]<]0.0 seconds[>[" in text_2fps
    assert "]<]3.0 seconds[>[" in text_2fps
    assert "]<]1.5 seconds[>[" in text_4fps

    cache = MultiModalProcessorOnlyCache(mm_processor.info.ctx.model_config)

    # Identical frames with the FPS changing 2 -> 4 must miss each time; the
    # repeated 4 FPS request then hits.
    hashes_2fps = ref_2fps["mm_hashes"]["video"]
    hashes_4fps = ref_4fps["mm_hashes"]["video"]
    assert cache.is_cached(hashes_2fps) == [False]
    got_2fps = _process(mm_processor, metadata, cache)
    assert got_2fps["prompt_token_ids"] == ref_2fps["prompt_token_ids"]
    assert cache.is_cached(hashes_2fps) == [True]

    assert cache.is_cached(hashes_4fps) == [False]
    got_4fps = _process(mm_processor, dict(metadata, fps=4.0), cache)
    assert got_4fps["prompt_token_ids"] == ref_4fps["prompt_token_ids"]
    assert cache.is_cached(hashes_4fps) == [True]

    hit_4fps = _process(mm_processor, dict(metadata, fps=4.0), cache)
    assert hit_4fps["prompt_token_ids"] == ref_4fps["prompt_token_ids"]
