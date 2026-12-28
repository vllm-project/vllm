# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Region-level padding specifications for direct weight reload."""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class PaddingSpec:
    """Deterministic constant padding region in a parameter's TP-local
    checkpoint layout (before `process_weights_after_loading`)."""

    slices: tuple[slice | int, ...]
    fill_value: int | float = 0


def _validate_spec(param: torch.Tensor, spec: PaddingSpec) -> None:
    val, dtype = spec.fill_value, param.dtype
    if math.isnan(val):
        raise ValueError("PaddingSpec fill_value cannot be NaN")
    if val != 0:
        if not dtype.is_floating_point and (math.isinf(val) or int(val) != val):
            raise ValueError(
                f"PaddingSpec fill_value {val!r} is incompatible with {dtype}"
            )
        try:
            probe = torch.empty(1, dtype=dtype).fill_(val)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(
                f"PaddingSpec fill_value {val!r} is incompatible with {dtype}"
            ) from exc
        if (
            torch.isnan(probe)
            or (math.isfinite(val) and not torch.isfinite(probe))
            or (not dtype.is_floating_point and int(probe.item()) != val)
        ):
            raise ValueError(
                f"PaddingSpec fill_value {val!r} is not representable in {dtype}"
            )

    param[spec.slices]
    for dim, idx in enumerate(spec.slices):
        size = param.shape[dim]
        bounds = (idx.start, idx.stop) if isinstance(idx, slice) else (idx,)
        if any(
            b is not None and not (-size <= b < size + isinstance(idx, slice))
            for b in bounds
        ):
            raise IndexError(
                f"PaddingSpec {idx!r} out of bounds for dim {dim} of size {size}"
            )


def set_padding_specs(param: torch.Tensor, specs: Sequence[PaddingSpec]) -> None:
    """Attach region-level padding specs to a parameter."""
    specs = tuple(specs)
    for spec in specs:
        _validate_spec(param, spec)
    param.__dict__["padding_specs"] = specs


def get_padding_specs(param: torch.Tensor) -> tuple[PaddingSpec, ...]:
    """Return any region-level padding specs attached to a parameter."""
    return getattr(param, "padding_specs", ())


def covers_whole_tensor(param: torch.Tensor) -> bool:
    """Whether a single `PaddingSpec` covers all elements of `param`."""
    return param.numel() > 0 and any(
        all(not isinstance(i, slice) or i.step in (None, 1) for i in s.slices)
        and param.data[s.slices].numel() == param.numel()
        for s in get_padding_specs(param)
    )


@torch.no_grad()
def fill_padding_regions(tensors: Iterable[torch.Tensor]) -> None:
    """Fill all declared `PaddingSpec` regions across `tensors` in place."""
    for tensor in tensors:
        for spec in get_padding_specs(tensor):
            view = tensor.data[spec.slices]
            if spec.fill_value == 0:
                view.zero_()
            else:
                view.fill_(spec.fill_value)
