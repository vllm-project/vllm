# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Pack typed, 16-byte aligned views into the modular expert workspace."""

from functools import lru_cache
from math import isqrt, prod
from typing import NamedTuple

import torch

from .selector import MAX_TOKENS, Grouped, Panel, select

Geometry = tuple[int, int, int, int]


class Buffer(NamedTuple):
    name: str
    offset: int
    shape: tuple[int, ...]
    dtype: torch.dtype


def _tiles(routes: int, experts: int, height: int) -> int:
    # One short tile per active expert, then only whole tiles.
    active = min(experts, routes)
    return active + (routes - active) // height


@lru_cache(maxsize=256)
def _layout(tokens: int, geometry: Geometry) -> tuple[int, tuple[Buffer, ...]]:
    h, i, experts, top_k = geometry
    routes = tokens * top_k
    plan = select(tokens, geometry)
    offset = 0
    buffers = []

    def reserve(name: str, dtype: torch.dtype, *shape: int):
        nonlocal offset
        buffers.append(Buffer(name, offset, shape, dtype))
        offset += (prod(shape) * dtype.itemsize + 15) // 16 * 16

    reserve("mid", torch.bfloat16, routes, i)
    if isinstance(plan, Grouped):
        gate, down = plan.gate, plan.down
        reserve("x8", torch.float8_e4m3fn, tokens, h)
        reserve("sx", torch.float32, tokens)
        reserve("mid8", torch.float8_e4m3fn, routes, i)
        paired = down.metadata and not down.fold
        reserve("sm", torch.float32, routes * (2 if paired else 1))
        reserve("parts", torch.bfloat16, routes, h // down.windows)
        if down.sorted_rows:
            reserve("ordinals", torch.int32, routes)
        reserve("order", torch.int32, routes)
        reserve("total", torch.int32, 3)
        gate_tiles = _tiles(routes, experts, gate.bm)
        reserve("gate", torch.int32, gate_tiles, 3)
        if gate.bm != down.bm:
            reserve("down", torch.int32, _tiles(routes, experts, down.bm), 3)
        if isinstance(gate, Panel) and gate.complete:
            reserve("gate_done", torch.int32, gate_tiles)
        if down.complete:
            reserve("down_done", torch.int32, tokens * (h // down.bn))
    return offset, tuple(buffers)


@lru_cache(maxsize=256)
def workspace_size(tokens: int, geometry: Geometry) -> int:
    """BF16 elements for all chunks up to the profiled token count.

    A wider output window at a smaller M can need more scratch. Within
    each log-space bucket the size is monotone, so check its right edge.
    """
    tokens = min(tokens, MAX_TOKENS)
    if tokens == 0:
        return 0
    size = _layout(tokens, geometry)[0]
    for power in range(MAX_TOKENS.bit_length() - 1):
        last = isqrt(2 << (2 * power))
        if last >= tokens:
            break
        size = max(size, _layout(last, geometry)[0])
    return size // torch.bfloat16.itemsize


def views(
    workspace: torch.Tensor, tokens: int, geometry: Geometry
) -> dict[str, torch.Tensor]:
    size, layout = _layout(tokens, geometry)
    data = workspace.view(torch.uint8).view(-1)
    if data.numel() < size or (not data.is_meta and data.data_ptr() % 16):
        raise ValueError("FlyDSL MoE requires enough 16-byte aligned scratch")
    return {
        name: data.narrow(0, offset, prod(shape) * dtype.itemsize)
        .view(dtype)
        .view(shape)
        for name, offset, shape, dtype in layout
    }
