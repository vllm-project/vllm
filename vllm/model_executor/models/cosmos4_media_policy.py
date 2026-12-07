# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Media rules of Cosmos4 VLM training, restated without framework imports for the vLLM plugin.

Training sized media per conversation (``TokenizeData`` / ``BytesToMedia`` / ``video_decoder_qwen``
of the framework, run ``pre_exp030_101``): all images of a conversation share 8,192 tokens, all
videos share 8,192 tokens in proportion to their duration, videos are sampled at 4 frames per
second with an even frame count, and audio has 13 tokens per second without padding. The saved
preprocessor configs of the checkpoint do not carry these budgets, so the serving processor applies
them here. ``media_policy_test.py`` compares each rule with the framework implementation.
"""

import math
from dataclasses import dataclass

import torch

MAX_ASPECT_RATIO = 200
IMAGE_TOKEN_BUDGET = 8192
VIDEO_TOKEN_BUDGET = 8192
MIN_VIDEO_TOKENS = 16
TARGET_VIDEO_FPS = 4.0
MIN_VIDEO_FRAMES = 4
AUDIO_SAMPLING_RATE = 16000
AUDIO_HOP_LENGTH = 160
AUDIO_MEL_BINS = 128
AUDIO_FFT_SIZE = 400
# Longest clip the frontend takes in one piece, in seconds (``WhisperFeatureExtractor.chunk_length``).
AUDIO_CHUNK_SECONDS = 300


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Resize target of ``qwen_vl_utils.smart_resize``: both sides multiples of ``factor``, area in the pixel range."""
    if max(height, width) / min(height, width) > MAX_ASPECT_RATIO:
        raise ValueError(f"aspect ratio must be at most {MAX_ASPECT_RATIO}, got {height}x{width}")
    resized_height = max(factor, round(height / factor) * factor)
    resized_width = max(factor, round(width / factor) * factor)
    if resized_height * resized_width > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        resized_height = math.floor(height / beta / factor) * factor
        resized_width = math.floor(width / beta / factor) * factor
    elif resized_height * resized_width < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        resized_height = math.ceil(height * beta / factor) * factor
        resized_width = math.ceil(width * beta / factor) * factor
    return resized_height, resized_width


def image_max_pixels(num_images: int, patch_size: int, merge_size: int, token_budget: int = IMAGE_TOKEN_BUDGET) -> int:
    """Pixel cap of each image when ``num_images`` images share ``token_budget`` tokens."""
    if num_images < 1:
        raise ValueError(f"num_images must be positive, got {num_images}")
    return token_budget * (patch_size * merge_size) ** 2 // num_images


def budget_scoped_id(identifier: str, share: int) -> str:
    """Cache identity of a media item whose size follows its ``share`` of a budget of its request.

    Args:
        identifier: Identity of the item's content and request options.
        share: What the request leaves this item: the pixel cap of an image, the token budget of a video.

    Returns:
        An identity that differs whenever the share, and so possibly the item's size, differs.
    """
    return f"{identifier}-b{share}"


def video_token_budgets(
    durations: list[float], token_budget: int = VIDEO_TOKEN_BUDGET, min_tokens: int = MIN_VIDEO_TOKENS
) -> list[int]:
    """Token budget of each video: the shared budget split in proportion to duration, equally if one is unknown."""
    count = len(durations)
    if count == 1:
        return [token_budget]
    if all(duration > 0 for duration in durations):
        total = sum(durations)
        return [max(min_tokens, round(token_budget * duration / total)) for duration in durations]
    return [max(min_tokens, token_budget // count)] * count


@dataclass(frozen=True)
class VideoPlan:
    """Frames to keep of one video and the size they are resized to."""

    frame_positions: list[int]  # positions in [0, total_frames)
    height: int
    width: int


def plan_video(
    total_frames: int,
    video_fps: float,
    height: int,
    width: int,
    *,
    patch_size: int,
    merge_size: int,
    temporal_patch_size: int,
    min_height_width: int,
    token_budget: int = VIDEO_TOKEN_BUDGET,
    min_tokens: int = MIN_VIDEO_TOKENS,
    target_fps: float = TARGET_VIDEO_FPS,
) -> VideoPlan:
    """Frame selection and resize target of the training video decoder for one video.

    Args:
        total_frames: Frames available.
        video_fps: Frame rate of those frames.
        height: Native frame height.
        width: Native frame width.
        patch_size: Vision patch size.
        merge_size: Spatial merge size.
        temporal_patch_size: Frames per temporal patch.
        min_height_width: Side of the smallest image the processor accepts (256 for this checkpoint).
        token_budget: Vision tokens this video may use.
        min_tokens: Smallest token budget a video is given.
        target_fps: Sampling rate.
    """
    if total_frames < temporal_patch_size:
        raise ValueError(f"a video needs at least {temporal_patch_size} frames, got {total_frames}")
    pixels_per_token = (patch_size * merge_size) ** 2 * temporal_patch_size
    min_pixels = min_tokens * pixels_per_token
    max_pixels = token_budget * pixels_per_token
    max_frames = max(max_pixels // min_height_width**2 // temporal_patch_size, temporal_patch_size)
    min_frames = math.ceil(MIN_VIDEO_FRAMES / temporal_patch_size) * temporal_patch_size
    max_frames = math.floor(max_frames / temporal_patch_size) * temporal_patch_size
    requested = total_frames / video_fps * target_fps
    bounded = min(min(max(requested, min_frames), max_frames), total_frames)
    num_frames = math.floor(bounded / temporal_patch_size) * temporal_patch_size
    positions = torch.linspace(0, total_frames - 1, num_frames).round().long().tolist()  # [num_frames]
    max_pixels_per_frame = max_pixels // num_frames
    min_pixels_per_frame = min_pixels if max_pixels_per_frame >= min_pixels else (patch_size * merge_size) ** 2
    resized_height, resized_width = smart_resize(
        height, width, patch_size * merge_size, min_pixels_per_frame, max_pixels_per_frame
    )
    return VideoPlan(positions, resized_height, resized_width)


def audio_token_length(feature_length: int) -> int:
    """Audio tokens of a clip with ``feature_length`` mel frames (13 per 100 frames plus the remainder's share)."""
    remainder = feature_length % 100
    feature = (remainder - 1) // 2 + 1
    return ((feature - 1) // 2 + 1 - 1) // 2 + 1 + (feature_length // 100) * 13


def audio_token_ceiling(seconds: int) -> int:
    """Audio tokens of a clip ``seconds`` long, the longest the server decodes."""
    return audio_token_length(seconds * AUDIO_SAMPLING_RATE // AUDIO_HOP_LENGTH)
