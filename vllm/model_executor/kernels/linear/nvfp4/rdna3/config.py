# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache

from .selectors import rdna3, rdna35
from .selectors.rdna35 import select_config, select_decoded_matmul_config
from .types import (
    NVFP4_GROUP_SIZE,
    NvFp4DotConfig,
    NvFp4GemmConfig,
    NvFp4RowSplitConfig,
    NvFp4WmmaConfig,
    Schedule,
)

__all__ = [
    "NVFP4_GROUP_SIZE",
    "NvFp4DotConfig",
    "NvFp4GemmConfig",
    "NvFp4WmmaConfig",
    "NvFp4RowSplitConfig",
    "Schedule",
    "select_config",
    "select_decoded_matmul_config",
    "select_schedule",
]


@lru_cache(maxsize=512)
def select_schedule(
    m: int, n: int, k: int, num_cu: int, *, is_rdna35: bool, aligned: bool, bf16: bool
) -> Schedule:
    """Dispatch by generation and cache the schedule for this grid size."""
    selector = rdna35.select_schedule if is_rdna35 else rdna3.select_schedule
    return selector(m, n, k, num_cu, aligned=aligned, bf16=bf16)
