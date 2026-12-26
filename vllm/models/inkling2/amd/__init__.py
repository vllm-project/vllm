# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


def is_supported_rocm_arch() -> bool:
    """CDNA3 (gfx942, MI300 series), CDNA4 (gfx950, MI350 series), CDNA5
    (gfx1250, MI455X) or RDNA4 (gfx1200, gfx1201): the GPUs the ROCm port
    runs on. Call it only on ROCm."""
    from vllm.platforms.rocm import get_cdna_version, on_rdna4

    return get_cdna_version() in (3, 4, 5) or on_rdna4()
