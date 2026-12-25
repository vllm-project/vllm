# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility imports for callers outside the GPU model runner."""

from vllm.v1.worker.gpu.ubatch_utils import (
    SMControlContextManager,
    UBatchSlice,
    UBatchSlices,
    check_ubatch_thresholds,
    create_sm_control_context,
    get_num_ubatches,
    is_last_ubatch_empty,
    maybe_create_ubatch_slices,
)

__all__ = [
    "SMControlContextManager",
    "UBatchSlice",
    "UBatchSlices",
    "check_ubatch_thresholds",
    "create_sm_control_context",
    "get_num_ubatches",
    "is_last_ubatch_empty",
    "maybe_create_ubatch_slices",
]
