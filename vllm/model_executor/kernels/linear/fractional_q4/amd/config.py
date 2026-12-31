# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only layout eligibility and per-shape scheduling."""

from functools import lru_cache
from typing import get_args

import torch

from .rdna3.types import (
    DrafterW4A16V3Config,
    Rdna3Config,
    StrixDrafterW4A16Config,
    W4A16Schedule,
    WmmaConfig,
)
from .rdna4.types import Rdna4Config, W4A16Config
from .schedule import FractionalQ4RowSplitConfig, Schedule
from .selectors import gfx1100, gfx1151, rdna4
from .types import GROUP, Layout, Operation

_SELECTORS = {
    "gfx1100": gfx1100,
    "gfx1151": gfx1151,
    "gfx1200": rdna4,
    "gfx1201": rdna4,
}


def weight_layout(arch: str, n: int, k: int, bits: int) -> Layout:
    """The general kernels must accept any positive M before we retile."""
    if (
        arch not in _SELECTORS
        or arch == "gfx1200"  # Pending independent silicon validation.
        or bits not in (8, 16)
        or min(n, k) <= 0
        or k % GROUP
        or n % 32
    ):
        return Layout.CHECKPOINT
    if _SELECTORS[arch] is rdna4:
        if k > (32768 if bits == 8 else 33280):
            return Layout.CHECKPOINT
    elif bits == 16:
        return Layout.CENTERED
    return Layout.RDNA


def validate_schedule(
    schedule: Schedule, arch: str, layout: Layout, bits: int, m: int
) -> None:
    cfg = schedule.config
    if layout is Layout.CHECKPOINT:
        if cfg is not None:
            raise ValueError("Checkpoint weights require reference execution")
        return
    if isinstance(cfg, FractionalQ4RowSplitConfig):
        if cfg.split_row >= m:
            raise ValueError("Empty tail in row split")
        variants = (cfg.bulk, cfg.tail)
    else:
        variants = (cfg,)
    gfx12 = _SELECTORS[arch] is rdna4
    family = Rdna4Config if gfx12 else Rdna3Config
    for variant in variants:
        if type(variant) not in get_args(family):
            raise ValueError("No compatible kernel for packed weights")
        w16 = isinstance(
            variant,
            (
                W4A16Config,
                W4A16Schedule,
                StrixDrafterW4A16Config,
                DrafterW4A16V3Config,
            ),
        ) or (type(variant) is WmmaConfig and variant.bits == 16)
        expected = Layout.CENTERED if w16 and not gfx12 else Layout.RDNA
        if layout is not expected or bits != (16 if w16 else 8):
            raise ValueError(
                "Kernel does not match activation precision or weight layout"
            )


@lru_cache(maxsize=512)
def select_schedule(
    arch: str,
    m: int,
    n: int,
    k: int,
    bits: int,
    *,
    num_cu: int,
    operation: Operation,
    tp_size: int,
    dtype: torch.dtype,
    layout: Layout,
    alignment: int,
) -> Schedule:
    if layout is Layout.CHECKPOINT:
        return Schedule(config=None)
    if (
        m <= 0
        or tp_size < 1
        or num_cu < 1
        or dtype != torch.bfloat16
        or alignment < 16
        or operation not in (Operation.LINEAR, Operation.DRAFTER)
        or weight_layout(arch, n, k, bits) is not layout
    ):
        raise ValueError("Invalid packed fractional Q4 invocation")
    selector = _SELECTORS[arch]
    if selector is rdna4:
        cfg = rdna4.select_schedule(m, n, k, bits, arch=arch, tp_size=tp_size)
    else:
        cfg = selector.select_schedule(m, n, k, bits)
    schedule = Schedule(config=cfg)
    validate_schedule(schedule, arch, layout, bits, m)
    return schedule
