# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


def is_supported_rocm_arch() -> bool:
    """CDNA3 (gfx942, MI300 series) or CDNA4 (gfx950, MI350 series): the
    GPUs the ROCm port runs on. Call it only on ROCm."""
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() in (3, 4)
