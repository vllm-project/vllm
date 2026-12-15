# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Region-level padding specifications for direct weight reload and load plans."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch

from .geometry import byte_runs


@dataclass(frozen=True, slots=True)
class PaddingSpec:
    """Padding region within a parameter's checkpoint layout.

    Args:
        slices: Indexing tuple in checkpoint-layout coordinates selecting the
            padding elements.
        fill_value: Deterministic constant written to the padding region on
            reload (for example `0` for weights, `1` for block scales, or
            `float("-inf")` for attention sinks).

    """

    slices: tuple[slice | int, ...]
    fill_value: int | float = 0


def set_padding_specs(param: torch.Tensor, specs: Sequence[PaddingSpec]) -> None:
    """Attach region-level padding specs to a parameter."""
    param.padding_specs = tuple(specs)  # type: ignore[attr-defined]


def get_padding_specs(param: torch.Tensor) -> tuple[PaddingSpec, ...]:
    """Return any region-level padding specs attached to a parameter."""
    return getattr(param, "padding_specs", ())


def padding_views(tensor: torch.Tensor) -> list[tuple[torch.Tensor, int | float]]:
    """Return non-empty `(view, fill_value)` pairs for `tensor`'s padding specs."""
    specs = get_padding_specs(tensor)
    if not specs:
        return []
    views: list[tuple[torch.Tensor, int | float]] = []
    data = tensor.data
    for spec in specs:
        view = data[spec.slices]
        if view.numel() > 0:
            views.append((view, spec.fill_value))
    return views


def _merge_runs(runs: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if not runs:
        return []
    ordered = sorted(runs)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, stop in ordered[1:]:
        prev_start, prev_stop = merged[-1]
        if start <= prev_stop:
            if stop > prev_stop:
                merged[-1] = (prev_start, stop)
        else:
            merged.append((start, stop))
    return merged


def tensor_byte_runs(tensor: torch.Tensor) -> list[tuple[int, int]]:
    """Merged `[start, stop)` byte intervals of `tensor` in its storage."""
    if tensor.numel() == 0:
        return []
    itemsize = tensor.dtype.itemsize
    return _merge_runs(
        byte_runs(
            int(tensor.storage_offset()) * itemsize,
            tuple(tensor.shape),
            tuple(tensor.stride()),
            itemsize,
        )
    )


def padding_byte_runs(tensor: torch.Tensor) -> list[tuple[int, int]]:
    """Merged `[start, stop)` byte intervals covered by `tensor`'s padding specs."""
    runs: list[tuple[int, int]] = []
    for view, _ in padding_views(tensor):
        runs.extend(tensor_byte_runs(view))
    return _merge_runs(runs)


def runs_covered(
    need: Sequence[tuple[int, int]], cover: Sequence[tuple[int, int]]
) -> bool:
    """Return whether every `[a, b)` in `need` lies inside the merged `cover` runs."""
    if not need:
        return True
    if not cover:
        return False
    j = 0
    for start, stop in need:
        while j < len(cover) and cover[j][1] <= start:
            j += 1
        if j >= len(cover) or cover[j][0] > start or cover[j][1] < stop:
            return False
    return True


@torch.no_grad()
def apply_fill_views(
    views_and_values: Iterable[tuple[torch.Tensor, int | float]],
) -> int:
    """Fill `(view, value)` pairs in batches grouped by device, dtype, and value."""
    groups: dict[tuple[torch.device, torch.dtype, int | float], list[torch.Tensor]] = (
        defaultdict(list)
    )
    total = 0
    for view, value in views_and_values:
        if view.numel() == 0:
            continue
        groups[(view.device, view.dtype, value)].append(view)
        total += 1

    for (_, _, value), views in groups.items():
        if value == 0:
            try:
                torch._foreach_zero_(views)
            except Exception:
                for view in views:
                    view.zero_()
        else:
            for view in views:
                view.fill_(value)
    return total


def fill_padding_regions(tensors: Iterable[torch.Tensor]) -> int:
    """Fill all declared `PaddingSpec` regions across `tensors` in place."""
    pairs: list[tuple[torch.Tensor, int | float]] = []
    for tensor in tensors:
        pairs.extend(padding_views(tensor))
    return apply_fill_views(pairs)
