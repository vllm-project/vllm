# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

from ..types import GROUP as GROUP


def segment_groups(groups: int) -> int:
    """Groups summed in one FP32 chain. Waves that split K split at segments."""
    for size in (13, 8):
        if groups % size == 0:
            return size
    return groups


@dataclass(frozen=True, kw_only=True)
class WeightLdsConfig:
    """Zero-scratch A-direct (weights-only LDS) W4A8 tile for RDNA 4 (gfx1201)."""

    bm: int
    bn: int
    waves_m: int
    waves_n: int
    k_stage: int = 64
    mode: str = "iu8"
    group_n: int = 8
    db_b: bool = False
    hint: int = 0


@dataclass(frozen=True, kw_only=True)
class StreamConfig:
    rows: int
    tiles: int
    waves: int
    hint: int


@dataclass(frozen=True, kw_only=True)
class StagedConfig:
    tiles: int
    rows: int = 64
    bands: int = 2
    wave_tiles: int = 2
    hint: int = 0
    double_buffer: bool = True


@dataclass(frozen=True, kw_only=True)
class W4A16Config:
    pass


@dataclass(frozen=True, kw_only=True)
class DecodeDotConfig:
    rows: int
    bn: int = 64
    hint: int = 1
    depth: int = 3


@dataclass(frozen=True, kw_only=True)
class DecodeWmmaConfig:
    """Decode up to 16 rows, with direct or LDS-staged activation loads."""

    waves_n: int
    stage_x: bool = False
    prefetch_depth: int = 1
    hint: int = 1

    @property
    def tiles_n(self) -> int:
        # A direct load feeds both 16-column tiles in a packed weight strip.
        return 1 if self.stage_x else 2

    @property
    def bn(self) -> int:
        return 16 * self.tiles_n * self.waves_n

    def __post_init__(self):
        if self.stage_x:
            if self.waves_n not in (2, 4, 8) or self.prefetch_depth not in (2, 3):
                raise ValueError("Invalid staged decode WMMA geometry")
        elif self.waves_n not in (1, 2) or self.prefetch_depth != 1:
            raise ValueError("Invalid register decode WMMA geometry")


Rdna4Config = (
    DecodeDotConfig
    | DecodeWmmaConfig
    | StagedConfig
    | WeightLdsConfig
    | StreamConfig
    | W4A16Config
)
