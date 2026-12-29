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
    num_blocks = len(block_ids)
    data_refs = kv_caches.group_data_refs[group_idx]

    ptrs = np.empty(num_blocks * len(data_refs), dtype=np.uint64)
    sizes = np.empty(num_blocks * len(data_refs), dtype=np.uint64)
    for i, data_ref in enumerate(data_refs):
        tensor = kv_caches.tensors[data_ref.tensor_idx].tensor
        base_ptr = np.uint64(tensor.data_ptr())
        row_stride = np.uint64(tensor.stride(0))
        ops = slice(i * num_blocks, (i + 1) * num_blocks)
        ptrs[ops] = base_ptr + block_ids * row_stride
        sizes[ops] = data_ref.page_size_bytes

    return DevicePointers(
        group_idx=group_idx,
        ptrs=ptrs,
        sizes=sizes,
        num_blocks=num_blocks,
        num_data_refs=len(data_refs),
        block_index=device_spec.block_index,
    )
