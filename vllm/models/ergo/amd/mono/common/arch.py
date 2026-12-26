# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GPU architecture the Ergo mono kernels are compiled for.

The kernels were written for gfx950 (MI355X, CDNA4). gfx942 (MI300X, MI325X)
has no `v_mfma_f32_16x16x32_bf16`, no `v_permlane16_swap` / `v_permlane32_swap`,
and no scaled f8f6f4 MFMA. Helpers that differ test `GFX942`.
"""

import os

from flydsl.runtime.device import get_rocm_arch


def target_arch() -> str:
    """The architecture FlyDSL compiles for, as FlyDSL's ROCm backend picks it."""
    arch = os.environ.get("ARCH") or get_rocm_arch()
    return arch.lower().split(":")[0]


GFX942 = target_arch().startswith("gfx942")
