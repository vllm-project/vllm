# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from dataclasses import dataclass
from functools import cache, lru_cache

import torch

from .config import (
    MAX_LOCAL_ROUTES,
    PALETTE_WORDS,
    SCALE_CODES,
    dot_layout,
)
from .selector import Schedule, select_config


def _tile_capacity(routes: int, experts: int, block_m: int) -> int:
    # sum(ceil(M_e/BM)) <= ceil(sum(M_e)/BM) + active_experts - 1.
    return max(0, min(routes, math.ceil(routes / block_m) + min(experts, routes) - 1))


def _use_local_schedule(routes: int, experts: int, schedule: Schedule) -> bool:
    # At 1024 distinct routes the 10-bit tile count can overflow.
    return (
        routes <= MAX_LOCAL_ROUTES
        and experts < MAX_LOCAL_ROUTES
        and schedule is not Schedule.LONG
    )


def _metadata_shapes(
    routes: int, experts: int, schedule: Schedule, rows: int, gate_rows: int
) -> dict[str, tuple[int, ...]]:
    if schedule is Schedule.STRIPS:
        return {"palette": (2 * min(experts, routes), SCALE_CODES, PALETTE_WORDS)}

    def descriptors(rows: int) -> tuple[int, int]:
        return (_tile_capacity(routes, experts, rows), 3)

    counters = 4 if schedule is Schedule.LONG else 3
    # Place the 128-bit palette first to keep it aligned.
    spec = {
        "palette": (2 * experts, SCALE_CODES, PALETTE_WORDS),
        "sorted_ids": (routes,),
        "tiles": descriptors(rows),
        "total": (counters,),
    }
    if schedule in (Schedule.BATCHED, Schedule.LONG):
        spec["gate_tiles"] = descriptors(gate_rows)
    elif schedule is Schedule.MIXED:
        spec["light"] = (min(routes, experts), 3)
    if schedule is Schedule.LONG:
        spec["short_down"] = (experts, 3)
    if not _use_local_schedule(routes, experts, schedule):
        spec.update(dict.fromkeys(("counts", "offsets", "cursors"), (experts,)))
    return spec


@dataclass(frozen=True)
class WorkspacePlan:
    schedule: Schedule
    direct_order: bool
    rows: int
    gate_rows: int
    gate_dot: tuple[int, int]
    down_dot: tuple[int, int]
    routes: int
    hidden: int
    intermediate: int
    metadata: tuple[tuple[str, tuple[int, ...], int], ...]

    @property
    def shapes(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        # The BF16 contribution buffer is followed by int32 descriptors.
        words = sum(count for _, _, count in self.metadata)
        return (self.routes, self.intermediate), (
            self.routes * self.hidden + 2 * words,
        )

    def views(
        self, activated: torch.Tensor, workspace: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        end = self.routes * self.hidden
        storage = {
            "activated": activated.view(self.routes, self.intermediate),
            "parts": workspace[:end].view(self.routes, self.hidden),
        }
        metadata = workspace[end:].view(torch.int32)
        for name, shape, count in self.metadata:
            storage[name] = metadata[:count].view(shape)
            metadata = metadata[count:]
        return storage


@cache
def _on_gfx1151(device: int) -> bool:
    return torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx1151")


def workspace_plan(
    tokens: int, topk: int, experts: int, hidden: int, intermediate: int
) -> WorkspacePlan:
    return _workspace_plan(
        tokens,
        topk,
        experts,
        hidden,
        intermediate,
        _on_gfx1151(torch.accelerator.current_device_index()),
    )


@lru_cache(maxsize=512)
def _workspace_plan(
    tokens: int, topk: int, experts: int, hidden: int, intermediate: int, gfx1151: bool
) -> WorkspacePlan:
    """Plan scratch storage without retaining any device tensors."""
    routes = tokens * topk
    if max(routes * hidden, routes * intermediate, hidden * intermediate) >= 2**31:
        raise ValueError(
            "RDNA 3 NVFP4 MoE requires signed 32-bit intra-expert and workspace indices"
        )
    config = select_config(hidden, intermediate, experts, topk, gfx1151)
    schedule = config.schedule(tokens)
    direct_order = schedule is Schedule.STRIPS and config.direct_order(tokens)
    gate_steps = (
        config.batched_steps if schedule is Schedule.BATCHED else config.gate_steps
    )
    rows = config.block_rows(schedule)
    gate_rows = config.gate_rows(schedule, tokens, routes, experts)
    shapes = _metadata_shapes(routes, experts, schedule, rows, gate_rows)
    return WorkspacePlan(
        schedule=schedule,
        direct_order=direct_order,
        rows=rows,
        gate_rows=gate_rows,
        gate_dot=dot_layout(hidden, True, gate_steps),
        down_dot=dot_layout(intermediate, False, config.down_steps),
        routes=routes,
        hidden=hidden,
        intermediate=intermediate,
        metadata=tuple(
            (name, shape, math.prod(shape)) for name, shape in shapes.items()
        ),
    )
