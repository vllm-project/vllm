# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Audio lengths and preselected video timestamps for Cosmos4."""

import math
import sys
from collections.abc import Mapping
from typing import Any

AUDIO_SAMPLING_RATE = 16000
AUDIO_HOP_LENGTH = 160
AUDIO_MEL_BINS = 128
AUDIO_FFT_SIZE = 400
# Longest clip the frontend takes in one piece, in seconds (``WhisperFeatureExtractor.chunk_length``).
AUDIO_CHUNK_SECONDS = 300


def audio_token_length(feature_length: int) -> int:
    """Audio tokens of a clip with ``feature_length`` mel frames (13 per 100 frames plus the remainder's share)."""
    remainder = feature_length % 100
    feature = (remainder - 1) // 2 + 1
    return ((feature - 1) // 2 + 1 - 1) // 2 + 1 + (feature_length // 100) * 13


def audio_token_ceiling(seconds: int) -> int:
    """Audio tokens of a clip ``seconds`` long, the longest the server decodes."""
    return audio_token_length(seconds * AUDIO_SAMPLING_RATE // AUDIO_HOP_LENGTH)


def preselected_metadata(
    metadata: Mapping[str, Any], count: int, fps: float
) -> dict[str, Any]:
    """Return a new timeline for a complete set of preselected frames."""
    if isinstance(fps, bool) or not 0 < fps <= sys.float_info.max:
        raise ValueError("Preselected video fps must be finite and positive")
    indices = list(range(count))
    source = metadata.get("frames_indices")
    if (
        not count
        or count != metadata.get("total_num_frames")
        or source is None
        or list(source) != indices
    ):
        raise ValueError("Preselected video requires all frames from the video loader")
    duration = count / fps
    # Qwen3-VL adds two frame times before dividing by two.
    if not math.isfinite(duration) or not math.isfinite(2 * (count - 1) / fps):
        raise ValueError("Preselected video timeline must be finite")
    return {
        **metadata,
        "fps": float(fps),
        "duration": duration,
        "frames_indices": indices,
        "do_sample_frames": False,
    }
