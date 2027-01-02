# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute the schedule with the same layout used during packing."""

from functools import lru_cache

import torch

from .. import reference
from .config import SELECTORS, select_schedule
from .types import Layout, Operation


@lru_cache
def resolve_arch(arch: str) -> str:
    arch = arch.partition(":")[0]
    if arch not in SELECTORS:
        return ""
    try:
        import flydsl.compiler as flyc
    except (ImportError, OSError):
        return ""
    return arch if hasattr(flyc, "from_torch_tensor") else ""


def prepare(layout: Layout, qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor):
    from .rdna3.pack import pack

    return pack(qw, ws, off, centered=layout is Layout.CENTERED)


def linear(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    arch: str,
    bits: int,
    peak: torch.Tensor | None,
    num_cu: int,
    tp_size: int,
    operation: str,
    layout_name: str,
) -> torch.Tensor:
    layout = Layout(layout_name)
    if layout is Layout.CHECKPOINT:
        if bits == 16:
            return reference.w4a16(x, qw, ws, off)
        return reference.w4a8(*reference.act_quant(x, peak=peak), qw, ws, off)
    m, k = x.shape
    # BF16 slices may be contiguous but start at an unaligned storage offset.
    if x.storage_offset() % 8:
        x = x.clone(memory_format=torch.contiguous_format)
    schedule = select_schedule(
        arch,
        m,
        qw.shape[0],
        k,
        bits,
        num_cu=num_cu,
        tp_size=tp_size,
        operation=Operation(operation),
        dtype=x.dtype,
        layout=layout,
        alignment=16,
    )
    weights = qw, ws, off

    if arch in ("gfx1100", "gfx1151"):
        from .rdna3.dispatch import run

        return run(schedule.config, x, weights, peak, is_strix=arch == "gfx1151")
    from .rdna4.dispatch import run as run_rdna4

    return run_rdna4(schedule.config, x, weights, peak)
