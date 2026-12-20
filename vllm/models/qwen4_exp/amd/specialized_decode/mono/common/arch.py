# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GPU architecture the mono kernel is compiled for.

FlyDSL's ROCm backend compiles for `get_rocm_arch()`: FLYDSL_GPU_ARCH or
HSA_OVERRIDE_GFX_VERSION when one is set, otherwise the GPU it finds. The kernel
was written for gfx950 (MI355X). gfx942 (MI300X) has 64 KB of LDS a workgroup
instead of 160 KB and lacks several instructions the kernel uses: the 16x16x32
bf16 MFMA, v_permlane16_swap / v_permlane32_swap, the scaled f8f6f4 MFMA with
the MXFP4 conversions, and the OCP FP8 conversions. The code that differs tests
`GFX942` and takes another path there.
"""

from flydsl.runtime.device import get_rocm_arch


def target_arch() -> str:
    """The architecture FlyDSL compiles for, as its ROCm backend picks it."""
    return get_rocm_arch().split(":")[0]


GFX942 = target_arch().startswith("gfx942")
