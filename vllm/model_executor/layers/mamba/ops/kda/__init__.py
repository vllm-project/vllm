# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared Kimi Delta Attention kernels for packed and variable-length batches."""

from .fused_recurrent import fused_recurrent_kda, fused_recurrent_kda_packed_decode
from .packed_conv import packed_causal_conv1d_fn, packed_causal_conv1d_supported

__all__ = [
    "fused_recurrent_kda",
    "fused_recurrent_kda_packed_decode",
    "packed_causal_conv1d_fn",
    "packed_causal_conv1d_supported",
]
