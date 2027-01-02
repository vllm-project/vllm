# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Translate shared load-plan destinations into M2N receive operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from vllm.distributed.weight_transfer.m2n_common import (
    DESTINATION_SHARD_AXIS,
    M2NLayout,
    M2NParamMeta,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.model_executor.model_loader.reload.plan import Box


@dataclass(slots=True)
class M2NDestination:
    """One worker's receive operation for a parameter."""

    kind: Literal["direct", "staged", "fallback"]
    layout: M2NLayout
    box: Box = ()
    shape: tuple[int, ...] = ()
    tensor: torch.Tensor | None = None
    copies: tuple[tuple[tuple[slice, ...], torch.Tensor], ...] = ()
    loaded: tuple[str, ...] = ()
    """Runtime targets this receive completes, for `mark_loaded`."""


def _destination_box(meta: M2NParamMeta, layout: M2NLayout, worker: int) -> Box:
    box = [(0, size) for size in meta.shape]
    if layout.placements is not None:
        dim = layout.placements[DESTINATION_SHARD_AXIS]
        shards = layout.mesh.dims[DESTINATION_SHARD_AXIS]
        width = meta.shape[dim] // shards
        start = (worker % shards) * width
        box[dim] = (start, start + width)
    return tuple(box)


def accepted_layouts(
    boxes: tuple[Box, ...] | None,
    meta: M2NParamMeta,
    candidates: Sequence[M2NLayout],
    worker: int,
) -> int:
    """Bitmask over `candidates` whose box on this worker covers every box it
    needs."""
    mask = 0
    for index, layout in enumerate(candidates):
        box = _destination_box(meta, layout, worker)
        covers = all(
            all(a <= c and d <= b for (a, b), (c, d) in zip(box, part))
            for part in boxes or ()
        )
        mask |= int(covers) << index
    return mask


def plan_destination(
    layout: M2NLayout,
    dest: list[tuple[Box, torch.Tensor]] | None,
    meta: M2NParamMeta,
    worker: int,
) -> M2NDestination:
    """Direct receive when one contiguous wire-dtype target matches the box;
    staged copies otherwise; fallback when the plan has no destination."""
    box = _destination_box(meta, layout, worker)
    shape = tuple(stop - start for start, stop in box)
    if dest is None:
        return M2NDestination("fallback", layout, box, shape)
    if (
        len(dest) == 1
        and dest[0][0] == box
        and dest[0][1].is_contiguous()
        and dest[0][1].dtype == meta.dtype
    ):
        return M2NDestination(
            "direct", layout, box, shape, tensor=dest[0][1].view(shape)
        )
    copies = tuple(
        (
            tuple(slice(c - a, d - a) for (a, _), (c, d) in zip(box, part)),
            tensor,
        )
        for part, tensor in dest
    )
    return M2NDestination("staged", layout, box, shape, copies=copies)
