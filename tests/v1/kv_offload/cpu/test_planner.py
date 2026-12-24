# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the CPU offload copy planner."""

import numpy as np
import pytest
import torch

from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
    CopyRun,
    DevicePointers,
    GPULoadStoreSpec,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.rows import TensorRows
from vllm.v1.kv_offload.cpu.worker import CopyPlanner
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers


def _plan(
    planner: CopyPlanner, device_ptrs: DevicePointers, cpu_spec: CPULoadStoreSpec
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_copy_ops = planner._estimate_max_copy_ops(device_ptrs.group_block_counts)
    src = np.empty(num_copy_ops, dtype=np.uint64)
    dst = np.empty(num_copy_ops, dtype=np.uint64)
    sizes = np.empty(num_copy_ops, dtype=np.int64)
    op_idx, num_bytes = planner._fill_ops(device_ptrs, cpu_spec, src, dst, sizes)
    assert num_bytes == sizes[:op_idx].sum()
    return src[:op_idx], dst[:op_idx], sizes[:op_idx]


@pytest.mark.parametrize("device_to_cpu", [True, False])
def test_canonical_descriptors(device_to_cpu: bool) -> None:
    """A canonical page maps two local fragments onto two canonical fragments."""
    mapping = CanonicalPageMapping(
        canonical_page_size_bytes=0x20,
        local_page_size_bytes=0x40,
        runs=(
            CopyRun(
                local_offset=0,
                canonical_offset=0,
                fragment_size=0x10,
                num_fragments=2,
                local_stride=0x20,
                canonical_stride=0x10,
            ),
        ),
        num_writers=1,
        writer_index=0,
        parallelism_agnostic=True,
    )
    ref = CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=0x40, mapping=mapping)
    rows = TensorRows(base=0x1000, stride=0x40, size=0x40)
    planner = CopyPlanner([rows], 1, [[ref]], device_to_cpu, canonical_layout=True)

    device_ptrs = DevicePointers(
        ptrs=np.array([0x2000], dtype=np.uint64),
        sizes=np.array([0x40], dtype=np.uint64),
        group_block_counts=(1,),
        group_data_ref_counts=(1,),
        block_indices=(0,),
    )
    src, dst, sizes = _plan(planner, device_ptrs, CPULoadStoreSpec([0]))

    local = np.array([0x2000, 0x2020], dtype=np.uint64)
    canonical = np.array([0x1000, 0x1010], dtype=np.uint64)
    expected_src, expected_dst = (
        (local, canonical) if device_to_cpu else (canonical, local)
    )
    np.testing.assert_array_equal(src, expected_src)
    np.testing.assert_array_equal(dst, expected_dst)
    np.testing.assert_array_equal(sizes, [0x10, 0x10])


@pytest.mark.parametrize("canonical_layout", [False, True])
@pytest.mark.parametrize("device_to_cpu", [True, False])
def test_descriptors_across_groups(device_to_cpu: bool, canonical_layout: bool) -> None:
    """Groups share tensors, copy part of a page and start mid-chunk. Rows are
    wider than the bytes they hold."""

    def ref(tensor_idx: int, size: int) -> CanonicalKVCacheRef:
        run = CopyRun(0, 0, size, 1, size, size)
        mapping = CanonicalPageMapping(size, size, (run,), 4, 0, True)
        return CanonicalKVCacheRef(tensor_idx, size, mapping)

    pages = (512, 1024)
    device = [torch.empty(16, 2, page, dtype=torch.int8) for page in pages]
    cpu = [torch.empty(8, 4, page, dtype=torch.int8) for page in pages]
    refs = [[ref(1, 1024), ref(0, 500)], [ref(0, 512)], [ref(1, 1000)]]
    # Per group: (device block, CPU chunk, page within the 3-page chunk)
    copies = [[(9, 6, 2), (4, 2, 0), (7, 2, 1)], [], [(1, 5, 1), (3, 5, 2)]]
    kv_caches = CanonicalKVCaches(
        [CanonicalKVCacheTensor(t[:, 0], t.shape[2]) for t in device], refs
    )
    cpu_rows = [TensorRows.of(t[:, :3].flatten(1)) for t in cpu]
    planner = CopyPlanner(cpu_rows, 3, refs, device_to_cpu, canonical_layout)

    gpu_spec = GPULoadStoreSpec([9, 4, 7, 1, 3], (3, 0, 2), block_indices=(5, 0, 1))
    device_ptrs = resolve_device_pointers(gpu_spec, kv_caches)
    src, dst, sizes = _plan(planner, device_ptrs, CPULoadStoreSpec([6, 2, 5]))

    # Four ranks take turns storing canonical pages. This one stores every fourth.
    all_pages = not (canonical_layout and device_to_cpu)
    expected = [
        (
            device[r.tensor_idx][block].data_ptr(),
            cpu[r.tensor_idx][chunk, page].data_ptr(),
            r.page_size_bytes,
        )
        for group_refs, group_copies in zip(refs, copies)
        for r in group_refs
        for block, chunk, page in group_copies
        if all_pages or (3 * chunk + page) % 4 == 0
    ]
    device_addrs, cpu_addrs = (src, dst) if device_to_cpu else (dst, src)
    assert list(zip(device_addrs, cpu_addrs, sizes)) == expected
