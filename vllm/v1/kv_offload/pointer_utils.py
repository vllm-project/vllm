# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utility functions for resolving device (gpu,tpu,etc) pointers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_offload.base import DevicePointers

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import (
        CanonicalKVCaches,
        GPULoadStoreSpec,
    )


def chunk_layout(device_ptrs: DevicePointers, blocks_per_chunk: int) -> tuple[int, int]:
    """Return how many blocks of the first chunk to skip, and how many chunks
    the group's blocks span."""
    skip = device_ptrs.block_index % blocks_per_chunk
    return skip, cdiv(device_ptrs.num_blocks + skip, blocks_per_chunk)


def resolve_device_pointers(
    group_idx: int,
    device_spec: GPULoadStoreSpec,
    kv_caches: CanonicalKVCaches,
) -> DevicePointers:
    """Convert one KV group's logical block IDs to device memory pointers.
    GPU blocks_per_chunk is always 1, so resolution is a direct
    vectorized lookup: base_ptr + block_id * row_stride.
    """
    block_ids = device_spec.block_ids.astype(np.uint64)
    data_refs = kv_caches.group_data_refs[group_idx]
    tensors = [kv_caches.tensors[ref.tensor_idx].tensor for ref in data_refs]
    base_ptrs = np.array([t.data_ptr() for t in tensors], dtype=np.uint64)
    row_strides = np.array([t.stride(0) for t in tensors], dtype=np.uint64)
    page_sizes = np.array([r.page_size_bytes for r in data_refs], dtype=np.uint64)

    # One row per ref, one column per block
    ptrs = base_ptrs[:, None] + row_strides[:, None] * block_ids

    return DevicePointers(
        group_idx=group_idx,
        ptrs=ptrs.ravel(),
        sizes=page_sizes.repeat(len(block_ids)),
        num_blocks=len(block_ids),
        block_index=device_spec.block_index,
    )
