# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Audio lengths and preselected video timestamps for Cosmos4."""

import math
import sys
from collections.abc import Mapping
from typing import Any

from vllm import envs
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.models.qwen3_omni_moe_thinker import (
    _get_feat_extract_output_lengths as audio_token_length,
)
from vllm.multimodal.processing.context import is_profiling_media

AUDIO_SAMPLING_RATE = 16000
AUDIO_HOP_LENGTH = 160
AUDIO_MEL_BINS = 128
AUDIO_FFT_SIZE = 400
AUDIO_CHUNK_SECONDS = 300


def validate_audio_budget(lengths: list[int]) -> None:
    """Estimate the retained waveforms and features plus one Whisper extraction."""
    limit = envs.VLLM_MAX_MEDIA_PREPROCESSING_BYTES
    if not lengths or limit <= 0 or is_profiling_media():
        return

    bins = AUDIO_FFT_SIZE // 2 + 1
    fixed = (AUDIO_FFT_SIZE + bins * AUDIO_MEL_BINS) * 4
    frames = [samples // AUDIO_HOP_LENGTH for samples in lengths]
    retained = (sum(lengths) + sum(frames) * AUDIO_MEL_BINS) * 4
    longest = max(frames)
    spectrum = (longest + 1) * bins
    mel = longest * AUDIO_MEL_BINS
    # Peak during complex STFT magnitude or log-Mel scaling.
    scratch = max(lengths) * 8 + max(spectrum * 20, spectrum * 12 + mel * 16)
    if fixed + retained + scratch > limit:
        raise VLLMValidationError(
            "Cosmos4 audio preprocessing exceeds "
            f"VLLM_MAX_MEDIA_PREPROCESSING_BYTES={limit}.",
            parameter="audio",
        )


def audio_token_ceiling(seconds: int) -> int:
    """Count audio tokens for a clip `seconds` long, the server's limit."""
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
