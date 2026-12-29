# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the local CPU endpoint and its host-memory setup."""

import threading
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import torch

from tests.v1.kv_offload.cpu.helpers import (
    PAGE_SIZE,
    _cleanup_file,
    _nhd_mapping,
    _ref,
    _region,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
    CopyRun,
)
from vllm.v1.kv_offload.cpu import shared_offload_region as region_module
from vllm.v1.kv_offload.cpu.endpoints import local as endpoint_module
from vllm.v1.kv_offload.cpu.endpoints.local import (
    LocalCPUEndpoint,
    _canonical_block_sizes,
    _canonical_tensor_layout,
    pin_mmap_region,
)
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion


@pytest.fixture
def iid():
    """Fresh instance ID for each test."""
    return str(uuid.uuid4())


@pytest.fixture
def host_register(monkeypatch):
    """Mock the platform runtime's host registration with registrations capped
    at seven pages. The same unregister mock backs both pin_mmap_region's
    rollback path and the region's cleanup() on exit from `_region`.
    """
    runtime = MagicMock(spec=DeviceRuntime)
    register = runtime.register_host
    register.return_value = True
    unregister = runtime.unregister_host
    monkeypatch.setattr(endpoint_module, "MAX_HOST_REGISTER_CHUNK_BYTES", 7 * PAGE_SIZE)
    monkeypatch.setattr(endpoint_module, "MIN_HOST_REGISTER_SAVED_BYTES", PAGE_SIZE)
    monkeypatch.setattr(region_module, "_NOOP_REGISTRAR", runtime)
    return register, unregister


def test_local_endpoint_rows_and_cleanup(iid):
    """The endpoint exposes one row set per tensor and releases both the rows and
    the region on cleanup."""
    with _region(iid, num_chunks=4) as region:
        kv_caches = CanonicalKVCaches(
            tensors=[
                CanonicalKVCacheTensor(
                    tensor=torch.zeros(PAGE_SIZE, dtype=torch.int8),
                    page_size_bytes=PAGE_SIZE,
                )
            ],
            group_data_refs=[],
        )
        endpoint = LocalCPUEndpoint(
            kv_caches=kv_caches,
            blocks_per_chunk=1,
            num_cpu_chunks=4,
            mmap_region=region,
            runtime=MagicMock(spec=DeviceRuntime),
        )

        assert not endpoint.canonical_layout
        assert len(endpoint.cpu_rows) == 1
        assert endpoint.cpu_rows[0].size == PAGE_SIZE
        assert endpoint.cpu_rows[0].base >= region._base.data_ptr()

        endpoint.cleanup()
        assert region.mmap_obj is None

    assert endpoint.cpu_rows == []


@pytest.mark.parametrize("case", ["ready", "pin_fails", "stopped"])
def test_local_endpoint_deferred_setup(iid, host_register, monkeypatch, case):
    """The endpoint turns ready only after its region is pre-faulted and pinned."""
    register, _ = host_register
    register.return_value = case != "pin_fails"
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda _: None)
    with _region(iid, num_chunks=3, num_workers=2, rank=1, populate=False) as region:
        endpoint = LocalCPUEndpoint(
            kv_caches=CanonicalKVCaches(tensors=[], group_data_refs=[]),
            blocks_per_chunk=1,
            num_cpu_chunks=3,
            mmap_region=region,
            defer_host_setup=True,
            pin_pace=0.0,
            runtime=MagicMock(spec=DeviceRuntime),
        )
        if case == "stopped":
            endpoint._setup_stop.set()

        endpoint.start()
        assert endpoint._setup_thread is not None
        endpoint._setup_thread.join()

        assert endpoint.is_ready() == region.is_pinned == (case == "ready")
        assert register.called == (case != "stopped")


def test_local_endpoint_cleans_region_when_construction_fails(iid, monkeypatch):
    """A failure before host setup must release the region the spec created."""

    def fail() -> int:
        raise RuntimeError("device init failed")

    monkeypatch.setattr(torch.accelerator, "current_device_index", fail)
    with _region(iid, num_chunks=3) as region:
        with pytest.raises(RuntimeError, match="device init failed"):
            LocalCPUEndpoint(
                kv_caches=CanonicalKVCaches(tensors=[], group_data_refs=[]),
                blocks_per_chunk=1,
                num_cpu_chunks=3,
                mmap_region=region,
                defer_host_setup=True,
            )
        assert region.mmap_obj is None


def test_local_endpoint_aborts_caller_path_when_construction_fails(
    iid, tmp_path, monkeypatch
):
    """Construction failure removes a caller-owned path normal cleanup leaves."""
    path = tmp_path / "region.mmap"

    def fail() -> int:
        raise RuntimeError("device init failed")

    monkeypatch.setattr(torch.accelerator, "current_device_index", fail)
    with _region(
        iid, mmap_path=str(path), unlink_owner=False, populate=False
    ) as region:
        with pytest.raises(RuntimeError, match="device init failed"):
            LocalCPUEndpoint(
                kv_caches=CanonicalKVCaches(tensors=[], group_data_refs=[]),
                blocks_per_chunk=1,
                num_cpu_chunks=3,
                mmap_region=region,
                defer_host_setup=True,
            )
        assert not path.exists()


def test_stop_joins_deferred_setup(iid, monkeypatch):
    """stop() waits for an in-flight host setup before rows can be released."""
    entered = threading.Event()
    release = threading.Event()
    runtime = MagicMock(spec=DeviceRuntime)

    def block() -> None:
        entered.set()
        release.wait()

    runtime.relax_stream_capture.side_effect = block
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda _: None)
    with _region(iid, num_chunks=3, populate=False) as region:
        endpoint = LocalCPUEndpoint(
            kv_caches=CanonicalKVCaches(tensors=[], group_data_refs=[]),
            blocks_per_chunk=1,
            num_cpu_chunks=3,
            mmap_region=region,
            defer_host_setup=True,
            runtime=runtime,
        )
        endpoint.start()
        assert entered.wait(1.0)

        stopper = threading.Thread(target=endpoint.stop)
        stopper.start()
        assert stopper.is_alive()

        release.set()
        stopper.join(2.0)
        assert not stopper.is_alive()
        assert endpoint._setup_thread is not None
        assert not endpoint._setup_thread.is_alive()
        endpoint.cleanup()


def test_canonical_block_sizes_take_max_per_tensor():
    identity = CopyRun(0, 0, 512, 1, 512, 512)
    small = CanonicalPageMapping(2048, 512, (identity,), 1, 0, False)
    refs = [[_ref(_nhd_mapping(), 0), _ref(small, 0)], [_ref(small, 1)]]
    assert _canonical_block_sizes(refs, 2) == [4096, 2048]


def test_canonical_tensor_layout_resets_offsets_only_for_packed():
    """Non-packed layouts keep consecutive offsets across disjoint groups;
    packed layouts start each group at byte 0."""
    r4k = _ref(_nhd_mapping(), 0)
    r4k_b = _ref(_nhd_mapping(), 1)
    big_map = CanonicalPageMapping(
        8192, 8192, (CopyRun(0, 0, 8192, 1, 8192, 8192),), 1, 0, True
    )
    r8k = _ref(big_map, 2)
    assert _canonical_tensor_layout([[r4k, r4k_b], [r8k]], 3) == [
        (0, 4096),
        (4096, 4096),
        (8192, 8192),
    ]
    assert _canonical_tensor_layout([[r4k, r4k_b], [r8k]], 3, packed=True) == [
        (0, 4096),
        (4096, 4096),
        (0, 8192),
    ]


def test_local_endpoint_rejects_canonical_layout_exceeding_block_budget(iid):
    """Exceeding canonical_kv_bytes_per_block fails closed and cleans up the region."""
    kv_caches = CanonicalKVCaches(
        tensors=[
            CanonicalKVCacheTensor(
                tensor=torch.zeros(1024, dtype=torch.int8), page_size_bytes=1024
            )
        ],
        group_data_refs=[[_ref(_nhd_mapping(), 0)]],
    )
    with _region(iid, num_chunks=2) as region:
        with pytest.raises(
            ValueError,
            match=(
                r"Canonical KV offload layout \(4096 bytes\) "
                r"exceeds the canonical block budget \(2048 bytes\)\."
            ),
        ):
            LocalCPUEndpoint(
                kv_caches=kv_caches,
                blocks_per_chunk=1,
                num_cpu_chunks=2,
                mmap_region=region,
                canonical_layout=True,
                canonical_kv_bytes_per_block=2048,
                runtime=MagicMock(spec=DeviceRuntime),
            )
        assert region.mmap_obj is None

    with _region(iid, num_chunks=2) as region:
        endpoint = LocalCPUEndpoint(
            kv_caches=kv_caches,
            blocks_per_chunk=1,
            num_cpu_chunks=2,
            mmap_region=region,
            canonical_layout=True,
            canonical_kv_bytes_per_block=4096,
            runtime=MagicMock(spec=DeviceRuntime),
        )
        assert len(endpoint.cpu_rows) == 1
        assert endpoint.cpu_rows[0].size == 4096
        endpoint.cleanup()


@pytest.mark.parametrize("worker_slot_only", [False, True])
def test_pin_mmap_region_registers_row_aligned_chunks(
    iid, host_register, worker_slot_only
):
    """Chunks end on row boundaries: 3-page rows under a 7-page cap register
    as 6 + 6 + 3 pages, where a raw byte cap would give 7 + 7 + 1. A slot
    spanning the whole row registers the same way."""
    register, unregister = host_register
    with _region(iid, num_chunks=5, cpu_page_size=3 * PAGE_SIZE) as region:
        pin_mmap_region(region, worker_slot_only=worker_slot_only)
        base = region._base.data_ptr()
        assert register.call_args_list == [
            call(base, 6 * PAGE_SIZE),
            call(base + 6 * PAGE_SIZE, 6 * PAGE_SIZE),
            call(base + 12 * PAGE_SIZE, 3 * PAGE_SIZE),
        ]
        assert region.is_pinned

    assert unregister.call_args_list == [
        call(base + 12 * PAGE_SIZE),
        call(base + 6 * PAGE_SIZE),
        call(base),
    ]


def test_pin_mmap_region_paces_and_caps_chunks(iid, host_register, monkeypatch):
    """Paced pinning sleeps after each registration for pace x its duration,
    and max_chunk_bytes caps chunks at whole rows."""
    register, _ = host_register
    clock = iter(range(10**6))
    sleeps: list[float] = []
    fake_time = SimpleNamespace(
        monotonic=lambda: next(clock) / 1000, sleep=sleeps.append
    )
    monkeypatch.setattr(endpoint_module, "time", fake_time)
    with _region(iid, num_chunks=5, cpu_page_size=3 * PAGE_SIZE) as region:
        pin_mmap_region(region, max_chunk_bytes=4 * PAGE_SIZE, pace=2.0)
        assert [c.args[1] for c in register.call_args_list] == [3 * PAGE_SIZE] * 5
        assert sleeps == pytest.approx([0.002] * 5)


def test_pin_mmap_region_worker_slot_only_registers_own_slots(
    iid, host_register, monkeypatch
):
    """Rank 1's 1.5-page slot in 4-page rows registers pages [1, 3) of each row."""
    register, _ = host_register
    populate = MagicMock()
    monkeypatch.setattr(region_module, "_get_populate_write_fn", lambda _: populate)
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=3,
        rank=1,
        kv_bytes_per_chunk=4 * PAGE_SIZE,
        cpu_page_size=PAGE_SIZE + PAGE_SIZE // 2,
        unlink_owner=True,
    )
    try:
        pin_mmap_region(region, worker_slot_only=True)
        base = region._base.data_ptr() + PAGE_SIZE
        assert register.call_args_list == [
            call(base + row * 4 * PAGE_SIZE, 2 * PAGE_SIZE) for row in range(3)
        ]
        assert populate.call_args_list == [
            call(region.mmap_obj, (1 + row * 4) * PAGE_SIZE, 2 * PAGE_SIZE)
            for row in range(3)
        ]
    finally:
        region.cleanup()
        _cleanup_file(region.mmap_path)


def _unmapped_registration_region(num_chunks, slot_size, num_workers):
    """Describe a large region without allocating it; registration is mocked."""
    region = object.__new__(SharedOffloadRegion)
    region.rank = 1
    region.num_chunks = num_chunks
    region.page_size = PAGE_SIZE
    region.cpu_page_size = slot_size
    region._row_stride = num_workers * slot_size
    region.total_size_bytes = region.num_chunks * region._row_stride
    region._segments = [("unused", 0, region.total_size_bytes)]
    region._base = SimpleNamespace(data_ptr=lambda: 0x100000)
    region.pinned_addresses = []
    region.is_pinned = False
    return region


@pytest.mark.parametrize(
    "num_rows,slot_mib,own_slots",
    [(2, 2, False), (2, 3, True), ((1 << 16) + 1, 3, True)],
)
def test_pin_mmap_region_selects_by_savings_not_row_count(
    num_rows, slot_mib, own_slots
):
    """Small savings favor whole-region calls; large row counts do not disable slots."""
    slot = slot_mib * 1024**2
    region = _unmapped_registration_region(num_rows, slot, 2)
    registrations = []

    def register(ptr, size):
        registrations.append((ptr, size))
        return True

    runtime = MagicMock(spec=DeviceRuntime)
    runtime.register_host.side_effect = register
    region._registrar = runtime
    pin_mmap_region(region, worker_slot_only=True)

    assert region.is_pinned
    assert registrations == (
        [(0x100000 + (2 * row + 1) * slot, slot) for row in range(num_rows)]
        if own_slots
        else [(0x100000, region.total_size_bytes)]
    )


@pytest.mark.parametrize(
    ("num_chunks", "slot_mib", "expected_own_slab"),
    [(1024, 1, True), (2, 1, False)],
)
def test_pin_mmap_region_layer_major_selects_by_total_savings(
    num_chunks: int, slot_mib: int, expected_own_slab: bool
):
    """In layer-major mode each rank is one contiguous slab, so worker-slot
    pinning checks total bytes saved rather than per-row savings."""
    slot = slot_mib * 1024**2
    chunk_bytes = endpoint_module._DEFERRED_PIN_CHUNK_BYTES
    region = _unmapped_registration_region(num_chunks, slot, 2)
    region.layer_major = True
    region._views = []
    region._worker_offset = region.rank * num_chunks * slot
    registrations: list[tuple[int, int]] = []

    runtime = MagicMock(spec=DeviceRuntime)
    runtime.register_host.side_effect = lambda ptr, sz: (
        registrations.append((ptr, sz)) or True
    )
    region._registrar = runtime
    pin_mmap_region(region, worker_slot_only=True, max_chunk_bytes=chunk_bytes)

    assert region.is_pinned
    if expected_own_slab:
        worker_bytes = num_chunks * slot
        base = 0x100000 + region.rank * worker_bytes
        expected = [
            (base + off, min(chunk_bytes, worker_bytes - off))
            for off in range(0, worker_bytes, chunk_bytes)
        ]
        assert registrations == expected
    else:
        assert registrations == [(0x100000, region.total_size_bytes)]


@pytest.mark.parametrize("fail_at", [0, 1, 2])
def test_pin_mmap_region_failure_leaves_region_pageable(iid, host_register, fail_at):
    """A failed chunk unregisters the chunks before it on the same range, so
    the region is pinned whole or not at all."""
    register, unregister = host_register
    register.side_effect = [True] * fail_at + [False]
    with _region(iid, num_chunks=5, cpu_page_size=3 * PAGE_SIZE) as region:
        pin_mmap_region(region)
        base = region._base.data_ptr()
        assert not region.is_pinned
        assert region.pinned_addresses == []

    registered = [base + i * 6 * PAGE_SIZE for i in range(fail_at)]
    failed_size = min(6, 15 - 6 * fail_at) * PAGE_SIZE
    assert register.call_args_list == [
        *(call(address, 6 * PAGE_SIZE) for address in registered),
        call(base + fail_at * 6 * PAGE_SIZE, failed_size),
    ]
    assert unregister.call_args_list == [
        call(address) for address in reversed(registered)
    ]


def test_pin_mmap_region_stop_leaves_region_pageable(iid, host_register):
    register, unregister = host_register
    with _region(iid, num_chunks=5, cpu_page_size=3 * PAGE_SIZE) as region:
        pin_mmap_region(region, should_stop=lambda: register.call_count == 2)
        base = region._base.data_ptr()
        assert not region.is_pinned
    assert register.call_count == 2
    assert unregister.call_args_list == [call(base + 6 * PAGE_SIZE), call(base)]


def test_pin_mmap_region_when_host_register_unsupported_stays_pageable(
    iid, host_register
):
    """A platform without host registration support (register_host()
    returning False) leaves the region pageable instead of failing worker
    startup."""
    register, _ = host_register
    register.return_value = False
    with _region(iid) as region:
        pin_mmap_region(region)
        assert not region.is_pinned
        assert region.pinned_addresses == []


def test_pin_mmap_region_rejects_released_region():
    """Released regions fail with RuntimeError via base_tensor."""
    region = _unmapped_registration_region(
        num_chunks=2, slot_size=PAGE_SIZE, num_workers=2
    )
    region._registrar = MagicMock(spec=DeviceRuntime)
    region._base = None
    with pytest.raises(RuntimeError, match="Shared offload region has been released"):
        pin_mmap_region(region)
