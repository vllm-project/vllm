# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utility functions for resolving device (gpu,tpu,etc) pointers."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_offload.base import (
    DevicePointerGroupInfo,
    DevicePointers,
)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import (
        CanonicalKVCaches,
        GPULoadStoreSpec,
    )


def iter_pointer_groups(
    device_ptrs: DevicePointers,
    blocks_per_chunk: int,
) -> Iterator[DevicePointerGroupInfo]:
    """Iterate non-empty groups with pre-computed chunk/skip metadata."""
    dev_ptr_offset = 0
    for group_idx, (group_size, n_data_refs, block_idx) in enumerate(
        zip(
            device_ptrs.group_block_counts,
            device_ptrs.group_data_ref_counts,
            device_ptrs.block_indices,
        )
    ):
        if group_size == 0:
            continue
        skip = block_idx % blocks_per_chunk
        n_chunks = cdiv(group_size + skip, blocks_per_chunk)
        yield DevicePointerGroupInfo(
            group_idx=group_idx,
            group_size=group_size,
            n_data_refs=n_data_refs,
            skip=skip,
            n_chunks=n_chunks,
            dev_ptr_offset=dev_ptr_offset,
        )
        dev_ptr_offset += group_size * n_data_refs


class DevicePointerTable:
    """Base addresses, row strides and copy sizes for one cache registration."""

    def __init__(self, kv_caches: CanonicalKVCaches) -> None:
        self.ref_counts = tuple(map(len, kv_caches.group_data_refs))
        self.groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for refs in kv_caches.group_data_refs:
            tensors = [kv_caches.tensors[r.tensor_idx].tensor for r in refs]
            self.groups.append(
                (
                    np.array([t.data_ptr() for t in tensors], np.uint64)[:, None],
                    np.array([t.stride(0) for t in tensors], np.uint64)[:, None],
                    np.array([r.page_size_bytes for r in refs], np.uint64)[:, None],
                )
            )


def resolve_device_pointers(
    device_spec: GPULoadStoreSpec,
    kv_caches: CanonicalKVCaches,
) -> DevicePointers:
    """Convert logical block IDs to device memory pointers.
    GPU blocks_per_chunk is always 1, so resolution is a direct
    vectorized lookup: base_ptr + block_id * row_stride.
    """
    table = kv_caches.pointer_table or DevicePointerTable(kv_caches)
    block_ids = device_spec.block_ids.astype(np.uint64)
    group_sizes = device_spec.group_sizes
    block_indices = device_spec.block_indices

    assert len(group_sizes) == len(table.groups)
    assert len(block_indices) == len(group_sizes)

    num_copy_ops = sum(n * count for n, count in zip(group_sizes, table.ref_counts))

    ptrs = np.empty(num_copy_ops, dtype=np.uint64)
    sizes = np.empty_like(ptrs)

    blk_offset = 0
    op_idx = 0

    for group_size, (base, stride, page_size) in zip(group_sizes, table.groups):
        if group_size == 0:
            continue
        ids = block_ids[blk_offset : blk_offset + group_size]
        end_idx = op_idx + len(base) * group_size
        # Rows are references, columns are blocks. Write into the flat outputs.
        group_ptrs = ptrs[op_idx:end_idx].reshape(len(base), group_size)
        np.multiply(stride, ids, out=group_ptrs)
        group_ptrs += base
        sizes[op_idx:end_idx].reshape(group_ptrs.shape)[:] = page_size
        op_idx = end_idx
        blk_offset += group_size

    assert blk_offset == len(block_ids)
    assert op_idx == num_copy_ops

    return DevicePointers(
        ptrs=ptrs,
        sizes=sizes,
        group_block_counts=tuple(group_sizes),
        group_data_ref_counts=table.ref_counts,
        block_indices=tuple(block_indices),
    )
