# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from ..types import Schedule
from . import rdna35


def select_schedule(
    m: int, n: int, k: int, num_cu: int, *, aligned: bool, bf16: bool
) -> Schedule:
    """Prefer measured XTX schedules and size other grids using the CU count."""
    if num_cu == 48 and aligned and bf16:
        from ..gfx1100 import select_gfx1100

        measured = select_gfx1100(m, n, k)
        if measured is not None:
            return measured
    return rdna35.select_schedule(m, n, k, num_cu, aligned=aligned, bf16=bf16)
