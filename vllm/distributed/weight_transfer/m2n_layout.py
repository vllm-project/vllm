# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Translate shared load-plan destinations into M2N receive operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.distributed.weight_transfer.m2n_common import (
    DESTINATION_SHARD_AXIS,
    REPLICATED,
    M2NMesh,
    M2NParamMeta,
    Placements,
)

if TYPE_CHECKING:
    from vllm.model_executor.model_loader.reload.plan import Box


@dataclass(slots=True)
class M2NDestination:
    """One worker's receive operation on the session's destination mesh."""

    kind: str  # direct, staged, fallback
    placements: Placements | None = REPLICATED
    box: Box = ()
    tensor: torch.Tensor | None = None
    copies: tuple[tuple[tuple[slice, ...], torch.Tensor], ...] = ()

    @property
    def direct(self) -> bool:
        return self.kind == "direct"


def _destination_box(
    meta: M2NParamMeta, mesh: M2NMesh, placements: Placements | None, worker: int
) -> Box:
    box = [(0, size) for size in meta.shape]
    if placements is not None:
        dim = placements[DESTINATION_SHARD_AXIS]
        shards = mesh.dims[DESTINATION_SHARD_AXIS]
        width = meta.shape[dim] // shards
        start = (worker % shards) * width
        box[dim] = (start, start + width)
    return tuple(box)


def accepted_placements(
    dest: list[tuple[Box, torch.Tensor]] | None,
    meta: M2NParamMeta,
    mesh: M2NMesh,
    candidates: list[Placements | None],
    worker: int,
) -> int:
    """Placements on the fixed mesh that cover this worker's planned writes."""
    full = tuple((0, size) for size in meta.shape)
    mask = 0
    for index, placement in enumerate(candidates):
        box = _destination_box(meta, mesh, placement, worker)
        covers = (
            box == full
            if dest is None
            else all(
                all(a <= c and d <= b for (a, b), (c, d) in zip(box, part))
                for part, _ in dest
            )
        )
        mask |= int(covers) << index
    return mask


def plan_destination(
    placements: Placements | None,
    dest: list[tuple[Box, torch.Tensor]] | None,
    meta: M2NParamMeta,
    mesh: M2NMesh,
    worker: int,
) -> M2NDestination:
    """Receive directly when possible; otherwise copy from a wire-dtype box."""
    box = _destination_box(meta, mesh, placements, worker)
    if dest is None:
        return M2NDestination("fallback", placements, box)
    shape = tuple(stop - start for start, stop in box)
    if (
        len(dest) == 1
        and dest[0][0] == box
        and dest[0][1].is_contiguous()
        and dest[0][1].dtype == meta.dtype
    ):
        return M2NDestination("direct", placements, box, dest[0][1].view(shape))
    copies = tuple(
        (
            tuple(slice(c - a, d - a) for (a, _), (c, d) in zip(box, part)),
            tensor,
        )
        for part, tensor in dest
    )
    return M2NDestination("staged", placements, box, copies=copies)
