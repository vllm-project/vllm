# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from enum import Enum, auto

from .config import BLOCK, BLOCK_M, DOT_ROWS, MMA


class Schedule(Enum):
    STRIPS = auto()
    BATCHED = auto()
    MIXED = auto()
    LONG = auto()


@dataclass(frozen=True)
class ShapeConfig:
    # limits[0] selects direct route-major block order inside STRIPS.
    # limits[1:] are inclusive token limits for STRIPS, BATCHED and MIXED;
    # later tokens use LONG.
    limits: tuple[int, int, int, int]
    mixed_rows: int = MMA
    # LONG can switch down to cooperative tiles before the gate.
    wave_gate_limit: int = 0
    # Maximum route count that keeps the 128-row cooperative gate; zero means
    # 128 per expert.
    cooperative_route_limit: int = 0
    # LONG gate height above cooperative_route_limit.
    large_rows: int = 96
    # K16 groups per dot lane. BATCHED also covers busy experts.
    gate_steps: int = 4
    down_steps: int = 4
    batched_steps: int = 4

    def schedule(self, tokens: int) -> Schedule:
        for upper, schedule in zip(self.limits[1:], Schedule):
            if tokens <= upper:
                return schedule
        return Schedule.LONG

    def direct_order(self, tokens: int) -> bool:
        return tokens <= self.limits[0]

    def block_rows(self, schedule: Schedule) -> int:
        if schedule is Schedule.LONG:
            return BLOCK
        if schedule is Schedule.MIXED:
            return self.mixed_rows
        return MMA

    def gate_rows(
        self, schedule: Schedule, tokens: int, routes: int, experts: int
    ) -> int:
        # Zero means the gate needs no separate descriptor list.
        if schedule in (Schedule.BATCHED, Schedule.MIXED):
            return DOT_ROWS
        if schedule is Schedule.LONG:
            if tokens <= self.wave_gate_limit:
                return BLOCK_M
            limit = self.cooperative_route_limit or 128 * experts
            return 128 if routes <= limit else self.large_rows
        return 0


_DEFAULT = ShapeConfig((3, 12, 128, 1536))
_GFX1151 = {
    # (hidden, intermediate, experts, top_k)
    (2048, 512, 256, 2): ShapeConfig((3, 48, 128, 1536)),
    (2048, 512, 256, 8): ShapeConfig(
        (3, 12, 128, 639),
        mixed_rows=BLOCK_M,
        wave_gate_limit=2048,
        cooperative_route_limit=36608,
    ),
    (2048, 512, 256, 16): ShapeConfig((3, 12, 96, 1536)),
    (2048, 512, 512, 8): ShapeConfig((3, 12, 128, 1536)),
    (2048, 768, 128, 8): ShapeConfig(
        (3, 12, 104, 319), mixed_rows=BLOCK_M, wave_gate_limit=1280
    ),
    (2304, 1152, 128, 8): ShapeConfig(
        (2, 8, 20, 448),
        mixed_rows=BLOCK_M,
        wave_gate_limit=1280,
        large_rows=128,
        gate_steps=1,
        down_steps=2,
        batched_steps=1,
    ),
    (2560, 640, 512, 10): ShapeConfig(
        (3, 12, 63, 1023),
        mixed_rows=BLOCK_M,
        wave_gate_limit=2304,
        gate_steps=1,
        down_steps=2,
    ),
    (2816, 704, 128, 8): ShapeConfig(
        (3, 12, 48, 255),
        mixed_rows=BLOCK_M,
        wave_gate_limit=1280,
        gate_steps=1,
        down_steps=1,
        batched_steps=1,
    ),
}


def select_config(
    hidden: int, intermediate: int, experts: int, topk: int, gfx1151: bool
) -> ShapeConfig:
    if not gfx1151:
        return _DEFAULT
    return _GFX1151.get((hidden, intermediate, experts, topk), _DEFAULT)
