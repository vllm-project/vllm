# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the CPU offload copy planner."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from tests.v1.kv_offload.cpu.helpers import _ref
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


PAGE = 0x100


def _device_ptrs(*ptrs: int, size: int = PAGE) -> DevicePointers:
    return DevicePointers(
        ptrs=np.asarray(ptrs, dtype=np.uint64),
        sizes=np.full(len(ptrs), size, dtype=np.uint64),
        group_block_counts=(len(ptrs),),
        group_data_ref_counts=(1,),
        block_indices=(0,),
    )


@pytest.mark.parametrize("device_to_cpu", [True, False])
def test_direct_coalesces_contiguous_runs(device_to_cpu: bool) -> None:
    """Layer-major contiguous runs collapse into one descriptor per run."""
    rows = TensorRows(base=0x1000, stride=PAGE, size=PAGE)
    refs = [[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=PAGE)]]
    planner = CopyPlanner([rows], 1, refs, device_to_cpu)

    # Full single run: 4 consecutive blocks on both device and CPU.
    dev_ptrs = _device_ptrs(0x2000, 0x2000 + PAGE, 0x2000 + 2 * PAGE, 0x2000 + 3 * PAGE)
    src, dst, sizes = _plan(planner, dev_ptrs, CPULoadStoreSpec([2, 3, 4, 5]))
    exp_dev = np.array([0x2000], dtype=np.uint64)
    exp_cpu = np.array([0x1000 + 2 * PAGE], dtype=np.uint64)
    exp_src, exp_dst = (exp_dev, exp_cpu) if device_to_cpu else (exp_cpu, exp_dev)
    np.testing.assert_array_equal(src, exp_src)
    np.testing.assert_array_equal(dst, exp_dst)
    np.testing.assert_array_equal(sizes, [4 * PAGE])

    # Partial runs: break on device at idx 2, break on CPU at idx 4.
    dev_ptrs = _device_ptrs(
        0x2000,
        0x2000 + PAGE,
        0x5000,
        0x5000 + PAGE,
        0x5000 + 2 * PAGE,
    )
    src, dst, sizes = _plan(planner, dev_ptrs, CPULoadStoreSpec([0, 1, 2, 3, 10]))
    exp_dev = np.array([0x2000, 0x5000, 0x5000 + 2 * PAGE], dtype=np.uint64)
    exp_cpu = np.array([0x1000, 0x1000 + 2 * PAGE, 0x1000 + 10 * PAGE], dtype=np.uint64)
    exp_src, exp_dst = (exp_dev, exp_cpu) if device_to_cpu else (exp_cpu, exp_dev)
    np.testing.assert_array_equal(src, exp_src)
    np.testing.assert_array_equal(dst, exp_dst)
    np.testing.assert_array_equal(sizes, [2 * PAGE, 2 * PAGE, PAGE])


@pytest.mark.parametrize("layer_major", [True, False])
def test_direct_coalesces_blocks_per_chunk_with_skip(layer_major: bool) -> None:
    """blocks_per_chunk > 1 coalesces across chunks in layer-major and within
    each chunk in chunk-major, respecting skip_count."""
    bpc = 4
    row_size = bpc * PAGE
    stride = row_size if layer_major else 4 * row_size
    rows = TensorRows(base=0x1000, stride=stride, size=row_size)
    refs = [[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=PAGE)]]
    planner = CopyPlanner([rows], bpc, refs, device_to_cpu=True)

    # 8 contiguous sub-blocks starting at skip_count=2 across chunks [1, 2, 5]:
    # chunk 1 sub [2, 3], chunk 2 sub [0, 1, 2, 3], chunk 5 sub [0, 1].
    dev_ptrs = DevicePointers(
        ptrs=np.array([0x8000 + i * PAGE for i in range(8)], dtype=np.uint64),
        sizes=np.full(8, PAGE, dtype=np.uint64),
        group_block_counts=(8,),
        group_data_ref_counts=(1,),
        block_indices=(2,),
    )
    src, dst, sizes = _plan(planner, dev_ptrs, CPULoadStoreSpec([1, 2, 5]))
    if layer_major:
        # Chunks 1 and 2 merge into one 6-block run; chunk 5 is a 2-block run.
        np.testing.assert_array_equal(src, [0x8000, 0x8000 + 6 * PAGE])
        np.testing.assert_array_equal(
            dst, [0x1000 + stride + 2 * PAGE, 0x1000 + 5 * stride]
        )
        np.testing.assert_array_equal(sizes, [6 * PAGE, 2 * PAGE])
    else:
        # Chunk-major breaks at every chunk boundary -> 3 intra-chunk runs.
        np.testing.assert_array_equal(
            src, [0x8000, 0x8000 + 2 * PAGE, 0x8000 + 6 * PAGE]
        )
        np.testing.assert_array_equal(
            dst,
            [
                0x1000 + stride + 2 * PAGE,
                0x1000 + 2 * stride,
                0x1000 + 5 * stride,
            ],
        )
        np.testing.assert_array_equal(sizes, [2 * PAGE, 4 * PAGE, 2 * PAGE])


def test_direct_coalescing_splits_at_registration_boundaries() -> None:
    """Coalesced runs never straddle host-memory registration boundaries."""
    rows = TensorRows(base=0x1000, stride=PAGE, size=PAGE)
    refs = [[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=PAGE)]]
    # Registrations [0x1000, 0x1300), [0x1300, 0x1600), [0x1600, ...).
    boundaries = (0x1000 + 3 * PAGE, 0x1000 + 6 * PAGE)
    planner = CopyPlanner(
        [rows],
        1,
        refs,
        device_to_cpu=False,
        registration_boundaries=boundaries,
    )

    # Single contiguous run of 8 blocks spanning both interior boundaries.
    dev_ptrs = _device_ptrs(*(0x4000 + i * PAGE for i in range(8)))
    src, dst, sizes = _plan(planner, dev_ptrs, CPULoadStoreSpec(list(range(8))))
    np.testing.assert_array_equal(src, [0x1000, 0x1000 + 3 * PAGE, 0x1000 + 6 * PAGE])
    np.testing.assert_array_equal(dst, [0x4000, 0x4000 + 3 * PAGE, 0x4000 + 6 * PAGE])
    np.testing.assert_array_equal(sizes, [3 * PAGE, 3 * PAGE, 2 * PAGE])

    # Partial runs where the second run crosses the 0x1600 boundary.
    dev_ptrs = _device_ptrs(
        0x4000, 0x4000 + PAGE, 0x9000, 0x9000 + PAGE, 0x9000 + 2 * PAGE
    )
    src, dst, sizes = _plan(planner, dev_ptrs, CPULoadStoreSpec([0, 1, 5, 6, 7]))
    np.testing.assert_array_equal(src, [0x1000, 0x1000 + 5 * PAGE, 0x1000 + 6 * PAGE])
    np.testing.assert_array_equal(dst, [0x4000, 0x9000, 0x9000 + PAGE])
    np.testing.assert_array_equal(sizes, [2 * PAGE, PAGE, 2 * PAGE])


@pytest.mark.parametrize(
    ("start", "count", "run_lengths"),
    [(0, 2, [2]), (0, 3, [3]), (0, 6, [3, 3]), (3, 3, [3]), (6, 2, [2])],
)
def test_direct_registration_endpoints(start, count, run_lengths):
    """An exclusive end on a cut and a start in the final range need no split."""
    base = 0x1000
    planner = CopyPlanner(
        [TensorRows(base=base, stride=PAGE, size=PAGE)],
        1,
        [[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=PAGE)]],
        device_to_cpu=False,
        registration_boundaries=(base + 3 * PAGE, base + 6 * PAGE),
    )
    device = _device_ptrs(*(0x4000 + i * PAGE for i in range(count)))
    cpu = CPULoadStoreSpec(list(range(start, start + count)))
    src, dst, sizes = _plan(planner, device, cpu)
    offsets = np.cumsum([0, *run_lengths[:-1]]) * PAGE
    np.testing.assert_array_equal(src, base + start * PAGE + offsets)
    np.testing.assert_array_equal(dst, 0x4000 + offsets)
    np.testing.assert_array_equal(sizes, np.array(run_lengths) * PAGE)


def test_direct_coalescing_multilayer_partial_boundary_split() -> None:
    """When only a subset of multi-layer runs crosses a boundary, non-crossing
    runs before, between, and after still emit intact in order."""
    rows = [
        TensorRows(base=0x1000, stride=PAGE, size=PAGE),
        TensorRows(base=0x2000, stride=PAGE, size=PAGE),
        TensorRows(base=0x3000, stride=PAGE, size=PAGE),
    ]
    refs = [
        [
            CanonicalKVCacheRef(tensor_idx=i, page_size_bytes=PAGE)
            for i in range(len(rows))
        ]
    ]
    # Only layer 1's first run ([0x2000, 0x2200)) crosses 0x2100.
    planner = CopyPlanner(
        rows,
        1,
        refs,
        device_to_cpu=False,
        registration_boundaries=(0x2000 + PAGE,),
    )

    # Two runs per layer: blocks [0, 1] (2 pages) and [4, 5] (2 pages).
    ptrs = np.array(
        [
            0x4000,
            0x4000 + PAGE,
            0x5000,
            0x5000 + PAGE,
            0x6000,
            0x6000 + PAGE,
            0x7000,
            0x7000 + PAGE,
            0x8000,
            0x8000 + PAGE,
            0x9000,
            0x9000 + PAGE,
        ],
        dtype=np.uint64,
    )
    dev_ptrs = DevicePointers(
        ptrs=ptrs,
        sizes=np.full(len(ptrs), PAGE, dtype=np.uint64),
        group_block_counts=(4,),
        group_data_ref_counts=(3,),
        block_indices=(0,),
    )
    src, dst, sizes = _plan(planner, dev_ptrs, CPULoadStoreSpec([0, 1, 4, 5]))
    np.testing.assert_array_equal(
        src,
        [
            0x1000,
            0x1000 + 4 * PAGE,
            0x2000,
            0x2000 + PAGE,
            0x2000 + 4 * PAGE,
            0x3000,
            0x3000 + 4 * PAGE,
        ],
    )
    np.testing.assert_array_equal(
        dst,
        [0x4000, 0x5000, 0x6000, 0x6000 + PAGE, 0x7000, 0x8000, 0x9000],
    )
    np.testing.assert_array_equal(
        sizes,
        [2 * PAGE, 2 * PAGE, PAGE, PAGE, 2 * PAGE, 2 * PAGE, 2 * PAGE],
    )


def test_direct_coalescing_multilayer_uniform_and_heterogeneous_breaks() -> None:
    """Each layer's device breaks determine its own runs."""
    rows = [
        TensorRows(base=0x1000, stride=PAGE, size=PAGE),
        TensorRows(base=0x8000, stride=PAGE, size=PAGE),
    ]
    refs = [
        [
            CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=PAGE),
            CanonicalKVCacheRef(tensor_idx=1, page_size_bytes=PAGE),
        ]
    ]
    planner = CopyPlanner(rows, 1, refs, device_to_cpu=True)

    # Same breaks across both layers (run of 2 + run of 1).
    ptrs = np.array(
        [
            0x2000,
            0x2000 + PAGE,
            0x4000,
            0x5000,
            0x5000 + PAGE,
            0x7000,
        ],
        dtype=np.uint64,
    )
    dev_ptrs = DevicePointers(
        ptrs=ptrs,
        sizes=np.full(len(ptrs), PAGE, dtype=np.uint64),
        group_block_counts=(3,),
        group_data_ref_counts=(2,),
        block_indices=(0,),
    )
    src, dst, sizes = _plan(planner, dev_ptrs, CPULoadStoreSpec([0, 1, 2]))
    np.testing.assert_array_equal(src, [0x2000, 0x4000, 0x5000, 0x7000])
    np.testing.assert_array_equal(
        dst, [0x1000, 0x1000 + 2 * PAGE, 0x8000, 0x8000 + 2 * PAGE]
    )
    np.testing.assert_array_equal(sizes, [2 * PAGE, PAGE, 2 * PAGE, PAGE])

    # Layer 0 is fully contiguous while layer 1 breaks at index 1.
    ptrs_het = np.array(
        [
            0x2000,
            0x2000 + PAGE,
            0x2000 + 2 * PAGE,
            0x5000,
            0x9000,
            0x9000 + PAGE,
        ],
        dtype=np.uint64,
    )
    dev_ptrs_het = DevicePointers(
        ptrs=ptrs_het,
        sizes=np.full(len(ptrs_het), PAGE, dtype=np.uint64),
        group_block_counts=(3,),
        group_data_ref_counts=(2,),
        block_indices=(0,),
    )
    src, dst, sizes = _plan(planner, dev_ptrs_het, CPULoadStoreSpec([0, 1, 2]))
    np.testing.assert_array_equal(src, [0x2000, 0x5000, 0x9000])
    np.testing.assert_array_equal(dst, [0x1000, 0x8000, 0x8000 + PAGE])
    np.testing.assert_array_equal(sizes, [3 * PAGE, PAGE, 2 * PAGE])


def test_direct_store_skips_replica_and_uses_rank_slots() -> None:
    """A read-only group still occupies space in both input arrays."""
    planner = CopyPlanner(
        [TensorRows(base=0x1000, stride=PAGE, size=PAGE)],
        1,
        [[], [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=PAGE)]],
        device_to_cpu=True,
        rank=1,
    )
    device = DevicePointers(
        ptrs=np.array([0x2000, 0x3000, 0x3000 + PAGE], dtype=np.uint64),
        sizes=np.full(3, PAGE, dtype=np.uint64),
        group_block_counts=(1, 2),
        group_data_ref_counts=(1, 1),
        block_indices=(0, 0),
    )
    cpu = CPULoadStoreSpec([0, 1, 2], rank_chunk_ids=[[0, 1, 2], [0, 4, 5]])
    src, dst, sizes = _plan(planner, device, cpu)
    np.testing.assert_array_equal(src, [0x3000])
    np.testing.assert_array_equal(dst, [0x1000 + 4 * PAGE])
    np.testing.assert_array_equal(sizes, [2 * PAGE])


def test_direct_coalescing_across_multiple_groups_and_partial_page() -> None:
    """Coalescing in an earlier group compacts op_idx without corrupting later
    groups, and partial-page refs stay uncoalesced."""
    rows = [
        TensorRows(base=0x1000, stride=PAGE, size=PAGE),
        TensorRows(base=0x4000, stride=2 * PAGE, size=2 * PAGE),
    ]
    refs = [
        [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=PAGE)],
        [
            CanonicalKVCacheRef(tensor_idx=1, page_size_bytes=2 * PAGE),
            CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=PAGE - 16),
        ],
    ]
    planner = CopyPlanner(rows, 1, refs, device_to_cpu=True)

    ptrs = np.array(
        [
            # Group 0 (3 contiguous blocks -> 1 coalesced op)
            0x8000,
            0x8000 + PAGE,
            0x8000 + 2 * PAGE,
            # Group 1 ref 0 (2 contiguous full-page blocks -> 1 coalesced op)
            0xA000,
            0xA000 + 2 * PAGE,
            # Group 1 ref 1 (2 contiguous partial-page blocks -> 2 ops)
            0xC000,
            0xC000 + PAGE,
        ],
        dtype=np.uint64,
    )
    sizes_in = np.array(
        [PAGE, PAGE, PAGE, 2 * PAGE, 2 * PAGE, PAGE - 16, PAGE - 16], dtype=np.uint64
    )
    dev_ptrs = DevicePointers(
        ptrs=ptrs,
        sizes=sizes_in,
        group_block_counts=(3, 2),
        group_data_ref_counts=(1, 2),
        block_indices=(0, 0),
    )
    src, dst, sizes = _plan(planner, dev_ptrs, CPULoadStoreSpec([1, 2, 3, 4, 5]))
    np.testing.assert_array_equal(src, [0x8000, 0xA000, 0xC000, 0xC000 + PAGE])
    np.testing.assert_array_equal(
        dst, [0x1000 + PAGE, 0x4000 + 8 * PAGE, 0x1000 + 4 * PAGE, 0x1000 + 5 * PAGE]
    )
    np.testing.assert_array_equal(sizes, [3 * PAGE, 4 * PAGE, PAGE - 16, PAGE - 16])


@pytest.mark.parametrize("device_to_cpu", [True, False])
def test_canonical_plan_runs_and_writer_masks(device_to_cpu: bool) -> None:
    """Identical adjacent layers coalesce across empty/full/partial writer
    masks; zero-frag plans, distinct plans, and store writer rotation split runs."""
    plan_a = (
        CopyRun(0x00, 0x08, 0x10, 1, 0x10, 0x10),
        CopyRun(0x20, 0x18, 0x20, 1, 0x20, 0x20),
    )
    plan_b = (CopyRun(0x08, 0x10, 0x18, 1, 0x18, 0x18),)
    stride = 0x40
    rows = [
        TensorRows(base=0x1000 + i * 0x400, stride=stride, size=stride)
        for i in range(7)
    ]

    def mk(
        i: int, runs: tuple[CopyRun, ...], wi: int = 0, nw: int = 2
    ) -> CanonicalKVCacheRef:
        return _ref(CanonicalPageMapping(stride, stride, runs, nw, wi, True), i)

    def check(
        refs: list[CanonicalKVCacheRef],
        block_ids: list[int],
        expected_runs: list[tuple[int, int]],
        *,
        empty_prefix: bool = False,
        expected_mask_calls: int | None = None,
    ) -> None:
        groups = [[], refs] if empty_prefix else [refs]
        planner = CopyPlanner(rows, 1, groups, device_to_cpu, canonical_layout=True)
        assert planner._canonical_plan_runs is not None
        assert [
            (r.start, r.stop) for r in planner._canonical_plan_runs[-1]
        ] == expected_runs
        dev_bases = [0x8000 + i * 0x400 for i in range(len(refs))]
        ptrs = np.array(
            [b + j * stride for b in dev_bases for j in range(len(block_ids))],
            dtype=np.uint64,
        )
        dev_ptrs = DevicePointers(
            ptrs=ptrs,
            sizes=np.full(len(ptrs), stride, dtype=np.uint64),
            group_block_counts=(1, len(block_ids))
            if empty_prefix
            else (len(block_ids),),
            group_data_ref_counts=(0, len(refs)) if empty_prefix else (len(refs),),
            block_indices=(0, 0) if empty_prefix else (0,),
        )
        with patch.object(
            CanonicalPageMapping,
            "is_writer",
            autospec=True,
            wraps=CanonicalPageMapping.is_writer,
        ) as is_writer_spy:
            src, dst, sizes = _plan(
                planner,
                dev_ptrs,
                CPULoadStoreSpec([9, *block_ids] if empty_prefix else block_ids),
            )
        if expected_mask_calls is not None:
            assert is_writer_spy.call_count == expected_mask_calls
        expected = [
            (
                (dev_b + j * stride + r.local_offset)
                if device_to_cpu
                else (rows[ref.tensor_idx].base + pid * stride + r.canonical_offset),
                (rows[ref.tensor_idx].base + pid * stride + r.canonical_offset)
                if device_to_cpu
                else (dev_b + j * stride + r.local_offset),
                r.fragment_size,
            )
            for ref, dev_b in zip(refs, dev_bases)
            for j, pid in enumerate(block_ids)
            if ref.mapping is not None
            and (not device_to_cpu or ref.mapping.is_writer(pid))
            for r in ref.mapping.runs
        ]
        assert list(zip(src.tolist(), dst.tolist(), sizes.tolist())) == expected

    uniform_refs = [mk(i, plan_a, 1) for i in range(4)]
    for block_ids in ([0, 2], [1, 3], [0, 1, 2, 3]):
        check(uniform_refs, block_ids, [(0, 4)])

    mixed_refs = [
        mk(0, plan_a, 0),
        mk(1, plan_a, 0),
        mk(2, (), 0),
        mk(3, plan_a, 0),
        mk(4, plan_b, 0, nw=1),
        mk(5, plan_a, 0),
        mk(6, plan_a, 1),
    ]
    for block_ids in ([0, 1, 2], [1, 3], [0, 2]):
        check(
            mixed_refs,
            block_ids,
            [(0, 2), (3, 4), (4, 5), (5, 6), (6, 7)]
            if device_to_cpu
            else [(0, 2), (3, 4), (4, 5), (5, 7)],
            empty_prefix=True,
            expected_mask_calls=2 if device_to_cpu else 0,
        )
