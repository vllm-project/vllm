# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GPU architecture the mono kernels are compiled for.

FlyDSL compiles for the architecture in the ARCH environment variable, and
otherwise for the GPU it finds. The kernels were written for gfx950 (MI355X).
gfx942 (MI300X, MI325X) lacks several instructions they use: the scaled
f8f6f4 MFMA, the 16x16x32 bf16 MFMA, v_permlane16_swap / v_permlane32_swap
and the OCP FP8 conversions. Its FP8 format is FNUZ (bias 8, no negative
zero, 0x80 is NaN) instead of OCP. The helpers that differ test `GFX942`
and take another code path there.
"""

import os

from flydsl.runtime.device import get_rocm_arch

from .plan import FAST_CTAS, one_cta_a_cu


def target_arch() -> str:
    """The architecture FlyDSL compiles for, as FlyDSL's ROCm backend picks it."""
    arch = os.environ.get("ARCH") or get_rocm_arch()
    return arch.lower().split(":")[0]


GFX942 = target_arch().startswith("gfx942")


def k2_ctas(tp: int) -> int:
    """K2's CTAs of a build for this GPU: `grid.BLOCKS`, or one a CU
    (`plan.FAST_CTAS`: the fast build, `plan.one_cta_a_cu`,
    `layer.MonoBuild.fast`)."""
    # the grid needs the bound device: this module stays importable without one
    from .grid import BLOCKS

    return FAST_CTAS if GFX942 and one_cta_a_cu(tp) else BLOCKS
