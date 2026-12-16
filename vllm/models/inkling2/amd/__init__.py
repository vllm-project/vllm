# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


def is_supported_rocm_arch() -> bool:
    """Check whether Inkling 2 supports the current GPU. Call only on ROCm."""
    from vllm.platforms.rocm import get_cdna_version, on_gfx1151, on_rdna4

    return get_cdna_version() in (3, 4) or on_rdna4() or on_gfx1151()
