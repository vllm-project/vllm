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
class DecodeConfig:
    rows: int = 16
    bn: int = 64
    hint: int = 1


@dataclass(frozen=True, kw_only=True)
class DecodeDotConfig(DecodeConfig):
    depth: int = 3


@dataclass(frozen=True, kw_only=True)
class DecodeLdsConfig(DecodeConfig):
    depth: int = 2


@dataclass(frozen=True, kw_only=True)
class DecodeRegConfig(DecodeConfig):
    pass


Rdna4Config = (
    DecodeDotConfig
    | DecodeRegConfig
    | DecodeLdsConfig
    | StagedConfig
    | WeightLdsConfig
    | StreamConfig
    | W4A16Config
)
