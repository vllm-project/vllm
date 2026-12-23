# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Region-level padding specifications for direct weight reload."""

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Floating-point dtypes whose encoding has no infinity representation.
_NO_INF_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset(
    dt
    for name in (
        "float8_e4m3fn",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
    )
    if (dt := getattr(torch, name, None)) is not None
)


@dataclass(frozen=True, slots=True)
class PaddingSpec:
    """Deterministic constant padding region in a parameter's TP-local
    checkpoint layout (before `process_weights_after_loading`).

    Only describes constant padding slices disjoint from valid checkpoint data.
    Must not be used for runtime packed layouts, derived tensors, or values
    computed dynamically from checkpoint contents.

    Args:
        slices: Tuple of `slice | int` indices in checkpoint-layout coordinates.
        fill_value: Deterministic constant written to the padding region on
            reload (e.g. `0` for weights, `1` for block scales, `float("-inf")`
            for padded attention sinks).

    """

    slices: tuple[slice | int, ...]
    fill_value: int | float = 0


def _validate_fill_value(dtype: torch.dtype, fill_value: int | float) -> None:
    if dtype == torch.bool:
        if fill_value not in (0, 1, False, True):
            raise ValueError(
                f"PaddingSpec fill_value {fill_value!r} is incompatible with {dtype}"
            )
        return
    if isinstance(fill_value, bool) or not isinstance(fill_value, (int, float)):
        raise TypeError(
            f"PaddingSpec fill_value must be int or float, got {type(fill_value)}"
        )
    if math.isnan(fill_value):
        raise ValueError("PaddingSpec fill_value cannot be NaN")
    if dtype.is_complex:
        raise ValueError(f"PaddingSpec does not support complex dtype {dtype}")
    if dtype.is_floating_point:
        if math.isinf(fill_value):
            if dtype in _NO_INF_FLOAT_DTYPES:
                raise ValueError(
                    f"PaddingSpec fill_value {fill_value!r} is not representable "
                    f"in {dtype}"
                )
            return
        finfo = torch.finfo(dtype)
        if not (-finfo.max <= fill_value <= finfo.max):
            raise ValueError(f"PaddingSpec fill_value {fill_value!r} overflows {dtype}")
        return
    try:
        iinfo = torch.iinfo(dtype)
    except TypeError as exc:
        raise ValueError(f"PaddingSpec does not support dtype {dtype}") from exc
    if math.isinf(fill_value) or (
        isinstance(fill_value, float) and not fill_value.is_integer()
    ):
        raise ValueError(
            f"PaddingSpec fill_value {fill_value!r} is incompatible with {dtype}"
        )
    if not (iinfo.min <= int(fill_value) <= iinfo.max):
        raise ValueError(f"PaddingSpec fill_value {fill_value!r} overflows {dtype}")


def _normalize_spec_bounds(
    shape: tuple[int, ...], spec: PaddingSpec
) -> tuple[tuple[int, int], ...]:
    if not isinstance(spec, PaddingSpec):
        raise TypeError(f"Expected PaddingSpec, got {type(spec)}")
    if not isinstance(spec.slices, tuple) or not spec.slices:
        raise ValueError("PaddingSpec.slices must be a non-empty tuple")
    if len(spec.slices) > len(shape):
        raise IndexError(
            f"PaddingSpec has {len(spec.slices)} indices for {len(shape)}D tensor"
        )
    bounds: list[tuple[int, int]] = []
    for dim, idx in enumerate(spec.slices):
        size = shape[dim]
        if isinstance(idx, bool):
            raise TypeError("PaddingSpec slice indices cannot be bool")
        if isinstance(idx, int):
            if not (-size <= idx < size):
                raise IndexError(
                    f"PaddingSpec index {idx} out of bounds for dim {dim} "
                    f"of size {size}"
                )
            pos = idx + size if idx < 0 else idx
            bounds.append((pos, pos + 1))
        elif isinstance(idx, slice):
            step = 1 if idx.step is None else idx.step
            if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
                raise ValueError(
                    f"PaddingSpec slice step must be a positive int, got {idx.step!r}"
                )
            for bound in (idx.start, idx.stop):
                if bound is None:
                    continue
                if isinstance(bound, bool) or not isinstance(bound, int):
                    raise TypeError(
                        f"PaddingSpec slice bound must be int or None, got {bound!r}"
                    )
                if not (-size <= bound <= size):
                    raise IndexError(
                        f"PaddingSpec slice {idx} out of bounds for dim {dim} "
                        f"of size {size}"
                    )
            start = (
                0
                if idx.start is None
                else (idx.start + size if idx.start < 0 else idx.start)
            )
            stop = (
                size
                if idx.stop is None
                else (idx.stop + size if idx.stop < 0 else idx.stop)
            )
            if start > stop:
                raise ValueError(
                    f"PaddingSpec slice {idx} has start > stop on dim {dim} "
                    f"of size {size}"
                )
            bounds.append((start, stop))
        else:
            raise TypeError(
                f"PaddingSpec slice entries must be slice or int, got {type(idx)}"
            )
    bounds.extend((0, shape[dim]) for dim in range(len(spec.slices), len(shape)))
    return tuple(bounds)


def _bounds_overlap(
    a: tuple[tuple[int, int], ...], b: tuple[tuple[int, int], ...]
) -> bool:
    return all(max(a0, b0) < min(a1, b1) for (a0, a1), (b0, b1) in zip(a, b))


def _validate_padding_specs(
    tensor: torch.Tensor, specs: Sequence[PaddingSpec]
) -> tuple[PaddingSpec, ...]:
    validated = tuple(specs)
    shape = tuple(tensor.shape)
    bounds: list[tuple[tuple[int, int], ...]] = []
    for spec in validated:
        _validate_fill_value(tensor.dtype, spec.fill_value)
        bounds.append(_normalize_spec_bounds(shape, spec))
    for i in range(len(validated)):
        for j in range(i + 1, len(validated)):
            if validated[i].fill_value != validated[j].fill_value and _bounds_overlap(
                bounds[i], bounds[j]
            ):
                raise ValueError(
                    f"Conflicting PaddingSpec regions {validated[i]} and {validated[j]}"
                )
    return validated


def set_padding_specs(param: torch.Tensor, specs: Sequence[PaddingSpec]) -> None:
    """Attach validated region-level padding specs to a parameter."""
    validated = _validate_padding_specs(param, specs)
    if validated and getattr(param, "fill_on_reload", False):
        logger.warning_once(
            "Parameter has both padding_specs and legacy fill_on_reload=True; "
            "padding_specs takes precedence.",
            scope="process",
        )
    param.__dict__["padding_specs"] = validated


def get_padding_specs(param: torch.Tensor) -> tuple[PaddingSpec, ...]:
    """Return any region-level padding specs attached to a parameter."""
    return getattr(param, "padding_specs", ())


def padding_views(tensor: torch.Tensor) -> list[tuple[torch.Tensor, int | float]]:
    """Return non-empty `(view, fill_value)` pairs for `tensor`'s padding specs
    in its checkpoint layout."""
    specs = get_padding_specs(tensor)
    if not specs:
        return []
    _validate_padding_specs(tensor, specs)
    views: list[tuple[torch.Tensor, int | float]] = []
    data = tensor.data
    for spec in specs:
        view = data[spec.slices]
        if view.numel() > 0:
            views.append((view, spec.fill_value))
    return views


@torch.no_grad()
def _apply_fill_views(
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
            if len(views) == 1:
                views[0].zero_()
                continue
            try:
                torch._foreach_zero_(views)
            except (NotImplementedError, RuntimeError):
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
    return _apply_fill_views(pairs)
