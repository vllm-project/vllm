# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, field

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
class PrefillWeightLdsConfig(_BaseGemmConfig):
    group_n: int = 8
    w_hint: int = 0
    k_stage: int = 128


@dataclass(frozen=True, kw_only=True)
class PrefetchActivationLdsConfig:
    rolling: bool = False
    tiles_m: int
    waves_n: int
    w_hint: int = 0
    lds_cap_kb: int = 0


@dataclass(frozen=True, kw_only=True)
class Gfx11V3StreamConfig:
    """Schedule for persistent CU-aligned N-panel W4A8 (`1 <= M <= 16`)."""

    waves_n: int = 4  # BN = 16 * waves_n (default 64 -> 4 waves = 128 threads)
    persistent_wgs: int = 80  # 80 on 40-CU gfx1151 (2/CU), 192 on 96-CU gfx1100
    w_hint: int = 2  # 2 = SLC non-allocating on gfx1151, 0 on gfx1100
    lds_cap_kb: int = 0

    @property
    def bn(self) -> int:
        return 16 * self.waves_n


@dataclass(frozen=True, kw_only=True)
class XtxRegSplitConfig:
    split: int
    tiles_m: int
    waves_n: int
    w_hint: int


@dataclass(frozen=True, kw_only=True)
class XtxUnpackedLdsConfig:
    bm: int
    bn: int
    waves_m: int
    waves_n: int
    k_stage: int
    group_n: int
    w_hint: int


@dataclass(frozen=True, kw_only=True)
class XtxIu4Config:
    tiles_m: int
    waves_m: int
    tiles_n: int
    waves_n: int
    band_rows: int
    lead: int
    w_hint: int


@dataclass(frozen=True, kw_only=True)
class Gfx11V3AbIu4Config:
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
class PrefillConfig:
    tiles_m: int
    waves_n: int
    lead: int
    extra_smem: int = 0
    single_segment: bool = False


@dataclass(frozen=True, kw_only=True)
class W4A16Schedule:
    waves_m: int
    waves_n: int
    kw: int
    w_hint: int


@dataclass(frozen=True, kw_only=True)
class DrafterW4A16V3Config:
    """Configuration for one RDNA Drafter W4A16 v3 kernel schedule."""

    family: str  # "m16" | "m32" | "midm"
    waves_n: int  # m16/m32: 4/6/7/8 (BN=16*wn); midm: 2/4/8
    waves_m: int = 1  # m16/m32: 1; midm: 1/2
    tm: int = 1  # midm: BM = 16 * tm * waves_m
    tn: int = 1  # midm: BN = 16 * tn * waves_n
    depth: int = 2  # b128 FIFO depth: 2 or 3 (m16), 2 (m32/midm)
    w_hint: int = 0  # buffer_load aux hint (0=default, 1=NT on gfx12, 2=SLC)
    lds_cap_kb: int = 0  # zero-recompile dynamic smem cap (gfx1151 only)

    @property
    def bm(self) -> int:
        if self.family == "m16":
            return 16
        if self.family == "m32":
            return 32
        return 16 * self.tm * self.waves_m

    @property
    def bn(self) -> int:
        if self.family in ("m16", "m32"):
            return 16 * self.waves_n
        return 16 * self.tn * self.waves_n

    def __post_init__(self):
        if (
            self.depth not in (2, 3)
            or min(self.tm, self.tn, self.waves_n, self.waves_m) <= 0
        ):
            raise ValueError("Invalid DrafterW4A16V3Config dimensions")


@dataclass(frozen=True, kw_only=True)
class StrixDrafterW4A16Config:
    """K2-style 2 KiB contiguous-burst 1-pass W4A16 schedule for Strix Halo."""

    tiles_m: int  # 1 (M=1..16, full K256 double-buf) or 2 (M=17..32, K128 double-buf)
    waves_n: int  # 2, 4, 6, 7, or 8 (16 * waves_n output cols per WG)
    w_hint: int = 0  # buffer_load aux hint (0=default, 2=SLC streaming)
    lds_cap_kb: int = 0  # zero-recompile dynamic smem cap (default 0 per stx-15)

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m

    @property
    def bn(self) -> int:
        return 16 * self.waves_n


@dataclass(frozen=True, kw_only=True)
class DrafterM16Config(DrafterW4A16V3Config):
    family: str = field(default="m16", init=False)


@dataclass(frozen=True, kw_only=True)
class DrafterM32Config(DrafterW4A16V3Config):
    family: str = field(default="m32", init=False)


@dataclass(frozen=True, kw_only=True)
class DrafterMidMConfig(DrafterW4A16V3Config):
    family: str = field(default="midm", init=False)


@dataclass(frozen=True, kw_only=True)
class StrixDrafterM16Config(StrixDrafterW4A16Config):
    tiles_m: int = field(default=1, init=False)


@dataclass(frozen=True, kw_only=True)
class StrixDrafterM32Config(StrixDrafterW4A16Config):
    tiles_m: int = field(default=2, init=False)


Rdna3Config = (
    DotConfig
    | WmmaConfig
    | Iu8KSplitConfig
    | PrefillWeightLdsConfig
    | PrefetchActivationLdsConfig
    | Gfx11V3StreamConfig
    | XtxRegSplitConfig
    | XtxUnpackedLdsConfig
    | XtxIu4Config
    | Gfx11V3AbIu4Config
    | PrefillConfig
    | W4A16Schedule
    | DrafterM16Config
    | DrafterM32Config
    | DrafterMidMConfig
    | StrixDrafterM16Config
    | StrixDrafterM32Config
)
