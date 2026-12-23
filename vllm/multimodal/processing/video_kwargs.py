# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-video kwargs declarations available without importing model classes."""

from collections.abc import Mapping
from typing import Literal

VideoKwargScope = Literal["flat", "video_or_flat"]

QWEN3_VL_PER_VIDEO_KWARGS: Mapping[str, VideoKwargScope] = {
    "fps": "video_or_flat",
    "num_frames": "video_or_flat",
}
HYV4_PER_VIDEO_KWARGS: Mapping[str, VideoKwargScope] = {
    "second_per_grid_ts": "flat",
}

KNOWN_PER_VIDEO_KWARGS = {**QWEN3_VL_PER_VIDEO_KWARGS, **HYV4_PER_VIDEO_KWARGS}
