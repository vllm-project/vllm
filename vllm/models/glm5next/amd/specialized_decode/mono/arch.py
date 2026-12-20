# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GPU architecture the GLM-5.3-Flash MonoKernel is compiled for.

FlyDSL compiles for the architecture in FLYDSL_GPU_ARCH, and otherwise for the
GPU it finds. The kernels were written for gfx950 (MI355X); helpers that differ
on gfx942 (MI300X, MI325X) test `GFX942`."""

from flydsl.compiler.backends import current_target
from flydsl.runtime.device import SMEM_CAPACITY_MAP


def target_arch() -> str:
    """The architecture FlyDSL compiles for."""
    return current_target().arch.lower().split(":")[0]


GFX942 = target_arch().startswith("gfx942")
# the LDS one workgroup can allocate
LDS_BYTES = SMEM_CAPACITY_MAP[target_arch()]
