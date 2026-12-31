# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from enum import Enum

GROUP = 256


class Layout(Enum):
    CHECKPOINT = "checkpoint"
    RDNA = "rdna"
    CENTERED = "centered"


class Operation(Enum):
    LINEAR = "linear"
    DRAFTER = "drafter"


@dataclass(frozen=True, kw_only=True)
class _BaseGemmConfig:
    tiles_m: int
    tiles_n: int
    waves_m: int
    waves_n: int

    def __post_init__(self):
        if min(self.tiles_m, self.tiles_n, self.waves_m, self.waves_n) < 1:
            raise ValueError("Tile and wave dimensions must be positive")

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m * self.waves_m

    @property
    def bn(self) -> int:
        return 16 * self.tiles_n * self.waves_n
