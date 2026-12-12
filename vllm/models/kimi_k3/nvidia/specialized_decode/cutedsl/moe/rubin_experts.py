# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Seam to the Rubin (compute capability 10.7) routed-experts kernels.

The TP decode's routed experts run `experts.ExpertsKernel` (`experts_runtime`) on
every SM10x part. On Rubin, TP16 verify rows also have dedicated kernels: the 8-row
`RubinExpertsKernel` (`experts_rubin`), the 64-row grouped
`RubinGroupedExpertsKernel` (`experts_rubin64`) and the wide engines above 64 rows
(`experts_wide`, `experts_vw`). They share the packed FP4 weight path, die placement
and capacity machinery of the SM107 MegaMoE backend and landed with it. They read
the routed w2 as dense rows (`experts_rubin.W2_PITCH`, `experts_runtime.dense_w2`)
and take the three SiTU scalars of every experts kernel.

`experts_runtime`, `front` and `prepared` reach those kernels only through `kernels()`
/ `require()`. Every Rubin dispatch predicate (`experts_runtime.rubin`, `rubin64`,
`polled`, `polled64`, the wide-row tables) checks `available()` first, so a build
without the modules runs those rows on the generic `ExpertsKernel` path (or the
stock layer) exactly as on other parts, and nothing imports a missing module."""

import functools
import importlib
from types import SimpleNamespace

from ...shapes import Unsupported

# The Rubin experts modules of this package (the kernels and their layout helpers).
MODULES = ("experts_rubin", "experts_rubin64", "experts_wide", "experts_vw")


@functools.cache
def kernels() -> SimpleNamespace | None:
    """The Rubin experts modules as attributes (`kernels().experts_rubin`, ...), or
    None while they are not part of the tree. Other import errors propagate."""
    loaded = {}
    for name in MODULES:
        qualified = f"{__package__}.{name}"
        try:
            loaded[name] = importlib.import_module(qualified)
        except ModuleNotFoundError as e:
            if e.name != qualified:
                raise
            return None
    return SimpleNamespace(**loaded)


def available() -> bool:
    return kernels() is not None


def require(what: str) -> SimpleNamespace:
    """`kernels()`, or `Unsupported` naming `what` needed them."""
    found = kernels()
    if found is None:
        names = ", ".join(MODULES)
        raise Unsupported("moe", None, f"{what} needs the Rubin experts ({names})")
    return found
