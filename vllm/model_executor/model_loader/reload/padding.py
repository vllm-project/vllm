# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Region-level padding specifications for direct weight reload."""

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch

# Floating-point dtypes whose encoding has no infinity representation.
_NO_INF_DTYPES: frozenset[torch.dtype] = frozenset(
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
    checkpoint layout (before `process_weights_after_loading`)."""

    slices: tuple[slice | int, ...]
    fill_value: int | float = 0


def _validate_spec(param: torch.Tensor, spec: PaddingSpec) -> None:
    val = spec.fill_value
    dtype = param.dtype
    if math.isnan(val):
        raise ValueError("PaddingSpec fill_value cannot be NaN")
    if dtype.is_floating_point:
        if math.isinf(val):
            if dtype in _NO_INF_DTYPES:
                raise ValueError(
                    f"PaddingSpec fill_value {val!r} is not representable in {dtype}"
                )
        elif not (-torch.finfo(dtype).max <= val <= torch.finfo(dtype).max):
            raise ValueError(f"PaddingSpec fill_value {val!r} overflows {dtype}")
    else:
        iinfo = torch.iinfo(dtype)
        if math.isinf(val) or int(val) != val or not (iinfo.min <= val <= iinfo.max):
            raise ValueError(
                f"PaddingSpec fill_value {val!r} is incompatible with {dtype}"
            )

    if len(spec.slices) > param.ndim:
        raise IndexError(
            f"PaddingSpec has {len(spec.slices)} indices for {param.ndim}D tensor"
        )
    for dim, idx in enumerate(spec.slices):
        size = param.shape[dim]
        if isinstance(idx, slice):
            for bound in (idx.start, idx.stop):
                if bound is not None and not (-size <= bound <= size):
                    raise IndexError(
                        f"PaddingSpec slice {idx} out of bounds for dim {dim} "
                        f"of size {size}"
                    )
        elif not (-size <= idx < size):
            raise IndexError(
                f"PaddingSpec index {idx} out of bounds for dim {dim} of size {size}"
            )


def set_padding_specs(param: torch.Tensor, specs: Sequence[PaddingSpec]) -> None:
    """Attach region-level padding specs to a parameter."""
    validated = tuple(specs)
    for spec in validated:
        _validate_spec(param, spec)
    param.__dict__["padding_specs"] = validated


def get_padding_specs(param: torch.Tensor) -> tuple[PaddingSpec, ...]:
    """Return any region-level padding specs attached to a parameter."""
    return getattr(param, "padding_specs", ())


@torch.no_grad()
def fill_padding_regions(tensors: Iterable[torch.Tensor]) -> None:
    """Fill all declared `PaddingSpec` regions across `tensors` in place."""
    groups: dict[tuple[torch.device, torch.dtype, int | float], list[torch.Tensor]] = (
        defaultdict(list)
    )
    for tensor in tensors:
        data = tensor.data
        for spec in get_padding_specs(tensor):
            view = data[spec.slices]
            if view.numel() > 0:
                groups[(view.device, view.dtype, spec.fill_value)].append(view)

    for (_, _, value), views in groups.items():
        if value == 0 and len(views) > 1:
            try:
                torch._foreach_zero_(views)
                continue
            except (NotImplementedError, RuntimeError):
                pass
        for view in views:
            if value == 0:
                view.zero_()
            else:
                view.fill_(value)
