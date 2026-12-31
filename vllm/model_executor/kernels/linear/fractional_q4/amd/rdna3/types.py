# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import Literal

from ..types import _BaseGemmConfig


@dataclass(frozen=True, kw_only=True)
class DotConfig:
    rows: int
    split: int
    lds_cap_kb: int = 0

    def __post_init__(self):
        if self.rows not in (1, 4, 8, 16) or self.split not in (1, 4):
            raise ValueError("Invalid DotConfig dimensions")


@dataclass(frozen=True, kw_only=True)
class WmmaConfig:
    tiles_m: int
    split: int
    waves_n: int
    stage_k: int = 64
    lds_cap_kb: int = 0
    bits: int = 8

    def __post_init__(self):
        if (
            self.bits not in (8, 16)
            or self.stage_k not in (32, 64, 128)
            or min(self.tiles_m, self.waves_n, self.split) <= 0
        ):
            raise ValueError("Invalid WmmaConfig dimensions")


@dataclass(frozen=True, kw_only=True)
class Iu8KSplitConfig(_BaseGemmConfig):
    k_stage: int = 128
    split_k: int = 1
    group_n: int = 8
    w_hint: int = 0
    w_depth: int = 1
    single_segment: bool = False


@dataclass(frozen=True, kw_only=True)
class Iu8ActivationConfig:
    """One 16-column tile per wave with direct or shared activation loads.

    Direct loads use one wave per FP32 segment. Staged loads reuse the
    activations across N waves and reduce segments within each wave.
    """

    tiles_m: int
    waves_n: int
    stage_x: bool = False
    weight_load: Literal["rolling", "bulk"] = "rolling"
    w_hint: int = 0
    lds_cap_kb: int = 0

    def __post_init__(self):
        if self.stage_x:
            valid = self.waves_n in (4, 8) and self.weight_load in ("rolling", "bulk")
        else:
            valid = self.waves_n in (1, 2) and self.weight_load == "rolling"
        if self.tiles_m not in (1, 2) or not valid:
            raise ValueError("Invalid IU8 activation geometry")


@dataclass(frozen=True, kw_only=True)
class PersistentPanelConfig:
    """Schedule for persistent CU-aligned N-panel W4A8 (`1 <= M <= 16`)."""

    waves_n: int = 4  # BN = 16 * waves_n (default 64 -> 4 waves = 128 threads)
    persistent_wgs: int = 80  # 80 on 40-CU gfx1151 (2/CU), 192 on 96-CU gfx1100
    w_hint: int = 2  # 2 = SLC non-allocating on gfx1151, 0 on gfx1100
    lds_cap_kb: int = 0

    @property
    def bn(self) -> int:
        return 16 * self.waves_n


@dataclass(frozen=True, kw_only=True)
class Iu8WeightLdsConfig:
    """Double-buffer unpacked UINT8 weights across the wave grid."""

    bm: int
    bn: int
    waves_m: int
    waves_n: int
    k_stage: int
    group_n: int
    single_segment: bool = False

    def __post_init__(self):
        if (
            min(self.bm, self.bn, self.waves_m, self.waves_n, self.group_n) < 1
            or self.k_stage not in (64, 128)
            or self.bm % (16 * self.waves_m)
            or self.bn % (16 * self.waves_n)
            or (self.k_stage // 32 * (self.bn // 16)) % (self.waves_m * self.waves_n)
            or 2 * self.k_stage * self.bn > 64 * 1024
        ):
            raise ValueError("Invalid IU8 weight LDS geometry")


@dataclass(frozen=True, kw_only=True)
class Iu4Config:
    """One wave per 32 columns. Packed metadata uses activation-first WMMA."""

    tiles_m: int
    waves_n: int
    lead: int
    packed_metadata: bool = False
    extra_smem: int = 0

    def __post_init__(self):
        if (
            self.tiles_m not in (2, 3, 4)
            or self.lead not in (1, 2, 3)
            or self.waves_n not in (4, 8)
            or (not self.packed_metadata and self.waves_n != 4)
        ):
            raise ValueError("Invalid register IU4 geometry")


@dataclass(frozen=True, kw_only=True)
class Iu4LdsConfig:
    """Schedule for 2D wave-tiled A+B LDS `v_wmma_i32_16x16x16_iu4` W4A8."""

    bm: int  # 32, 64, or 128
    bn: int  # 64 or 128
    waves_m: int
    waves_n: int
    both_planes: bool = False  # True when TM*TN <= 2 (1x B load!)
    group_n: int = 4  # ROCm/plasm PR #144 N-panel MALL swizzle width
    w_hint: int = 0  # 2 = SLC streaming on wide Strix shapes
    lds_cap_kb: int = 0

    @property
    def waves(self) -> int:
        return self.waves_m * self.waves_n

    @property
    def tm(self) -> int:
        assert self.bm % (16 * self.waves_m) == 0
        return self.bm // (16 * self.waves_m)

    @property
    def tn(self) -> int:
        assert self.bn % (16 * self.waves_n) == 0
        return self.bn // (16 * self.waves_n)


@dataclass(frozen=True, kw_only=True)
class OnePassW4A16Config:
    waves_m: int
    waves_n: int
    kw: int
    w_hint: int


@dataclass(frozen=True, kw_only=True)
class W4A16WmmaConfig:
    """Staged BF16 WMMA. Each lane copies eight BF16 values per load."""

    waves_n: int
    stage_k: int = 256
    waves_m: int = 1
    tiles_m: int = 1
    tiles_n: int = 1
    weight_load: Literal["rolling", "bulk"] = "rolling"
    prefetch_depth: int = 2
    w_hint: int = 0
    lds_cap_kb: int = 0

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m * self.waves_m

    @property
    def bn(self) -> int:
        return 16 * self.tiles_n * self.waves_n

    def __post_init__(self):
        if self.weight_load not in ("rolling", "bulk"):
            raise ValueError("Invalid weight load policy")
        if self.prefetch_depth != 2 and not (
            self.prefetch_depth == 3
            and self.stage_k == 256
            and self.weight_load == "rolling"
        ):
            raise ValueError("Only rolling K256 supports three weight blocks")
        if self.stage_k == 64:
            valid = (
                self.weight_load == "rolling"
                and self.waves_m == 2
                and self.waves_n == 4
                and self.tiles_m == 2
                and self.tiles_n in (1, 2)
            )
        else:
            valid = (
                (self.stage_k, self.tiles_m) in ((256, 1), (128, 2))
                and self.waves_m == self.tiles_n == 1
                and self.waves_n in (4, 6, 7, 8)
            )
        if not valid:
            raise ValueError("Unsupported staged W4A16 WMMA geometry")


Rdna3Config = (
    DotConfig
    | WmmaConfig
    | Iu8KSplitConfig
    | Iu8ActivationConfig
    | PersistentPanelConfig
    | Iu8WeightLdsConfig
    | Iu4Config
    | Iu4LdsConfig
    | OnePassW4A16Config
    | W4A16WmmaConfig
)
