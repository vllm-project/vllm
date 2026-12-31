# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MooncakeStoreConnector host staging: batch planning, piece mapping and the
staged get/put contract with a fake store (CPU), plus a CUDA roundtrip."""

import ctypes
import itertools
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _make_bare_worker,
    _make_load_req,
    _make_store_recving_thread,
    _make_store_req,
    _make_store_sending_thread,
    _run_store_req,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    host_staging,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    worker as mooncake_store_worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.host_staging import (  # noqa: E501
    STAGING_ALIGNMENT,
    MooncakeHostStaging,
    StagingBatch,
    piece_copy_ranges,
    plan_staging_batches,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import (  # noqa: E501
    MooncakeStoreService,
)
from vllm.platforms import current_platform
from vllm.v1.simple_kv_offload import cuda_mem_ops

A = STAGING_ALIGNMENT
OBJECT_NOT_FOUND = -704
# torch.cuda.is_available() is also true on ROCm, which has no cuda-bindings.
needs_cuda = pytest.mark.skipif(
    not (current_platform.is_cuda() and torch.cuda.is_available()),
    reason="needs a CUDA GPU",
)


def test_plan_packs_keys_in_order_at_aligned_offsets():
    batches = plan_staging_batches([[100, 28], [A], [1, 1]], 4 * A)
    assert batches == [StagingBatch(0, 3, [0, A, 2 * A])]


def test_plan_starts_a_new_batch_when_the_buffer_is_full():
    batches = plan_staging_batches([[A + 1], [A], [A], [2 * A], [A]], 3 * A)
    assert batches == [
        StagingBatch(0, 2, [0, 2 * A]),
        StagingBatch(2, 4, [0, A]),
        StagingBatch(4, 5, [0]),
    ]


@pytest.mark.parametrize(
    "sizes, expected",
    [
        # A key larger than a buffer is moved directly, between staged batches.
        (
            [[A], [3 * A, A + 1], [A]],
            [
                StagingBatch(0, 1, [0]),
                StagingBatch(1, 2, None),
                StagingBatch(2, 3, [0]),
            ],
        ),
        # Every piece fits, but not the key as a whole.
        ([[2 * A, 2 * A + 1]], [StagingBatch(0, 1, None)]),
        ([], []),
    ],
)
def test_plan_moves_oversized_keys_directly(sizes, expected):
    assert plan_staging_batches(sizes, 4 * A) == expected


def _resolve(monkeypatch, configured=None, *, is_cuda=True, coherent=False, **setup):
    """Resolve on a fake platform; the defaults are the only default-on setup."""
    monkeypatch.setattr(host_staging.current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(host_staging, "uses_host_page_tables", lambda _: coherent)
    kwargs = {
        "mode": "embedded",
        "protocol": "tcp",
        "custom_mem_pool": False,
        "reuse_pd_transfer_engine": False,
    }
    return host_staging.resolve_host_staging_bytes(configured, **(kwargs | setup))


@pytest.mark.parametrize(
    "setup, expected",
    [
        ({}, host_staging.DEFAULT_HOST_STAGING_BYTES),
        ({"protocol": "rdma"}, 0),
        ({"protocol": "nvlink"}, 0),
        ({"mode": "standalone-store"}, 0),
        ({"custom_mem_pool": True}, 0),
        ({"reuse_pd_transfer_engine": True}, 0),
        ({"coherent": True}, 0),
        ({"is_cuda": False}, 0),
        # An explicit value wins over every default.
        ({"configured": 0}, 0),
        ({"configured": 4096, "protocol": "rdma", "coherent": True}, 4096),
    ],
)
def test_staging_is_on_by_default_only_for_local_memcpy(monkeypatch, setup, expected):
    monkeypatch.setattr(host_staging, "ensure_batch_memcpy", lambda: None)
    assert _resolve(monkeypatch, **setup) == expected


@pytest.mark.parametrize(
    "configured, is_cuda",
    [(True, True), (-1, True), (2 * A - 1, True), ("512", True), (4096, False)],
)
def test_invalid_host_staging_bytes_is_rejected(monkeypatch, configured, is_cuda):
    with pytest.raises(ValueError, match="host_staging_bytes"):
        _resolve(monkeypatch, configured, is_cuda=is_cuda)


def test_staging_stays_off_without_batch_memcpy(monkeypatch):
    """An old driver may resolve the symbol to a null pointer with success."""
    drv = pytest.importorskip("cuda.bindings.driver")
    monkeypatch.setattr(cuda_mem_ops, "_batch_memcpy", None)
    monkeypatch.setattr(cuda_mem_ops.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        drv, "cuGetProcAddress", lambda *_: (drv.CUresult.CUDA_SUCCESS, 0, None)
    )
    with pytest.raises(RuntimeError, match="cuMemcpyBatchAsync"):
        cuda_mem_ops.ensure_batch_memcpy()
    assert _resolve(monkeypatch) == 0


def test_batch_memcpy_of_nothing_is_a_noop(monkeypatch):
    fn = MagicMock()
    monkeypatch.setattr(cuda_mem_ops, "_batch_memcpy", (fn, 1))
    monkeypatch.setattr(cuda_mem_ops, "_max_batch_descriptors", 0)
    empty = np.array([], dtype=np.uint64)
    cuda_mem_ops.batch_memcpy(empty, empty, empty, MagicMock(cuda_stream=0), 1)
    fn.assert_not_called()


@needs_cuda
def test_uses_host_page_tables_reads_the_device_attribute():
    from cuda.bindings import driver as drv

    attr = drv.CUdevice_attribute
    attribute = attr.CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
    torch.cuda.init()
    _, device = drv.cuDeviceGet(0)
    _, value = drv.cuDeviceGetAttribute(attribute, device)
    assert host_staging.uses_host_page_tables(0) is bool(value)


def test_piece_copy_ranges_packs_each_keys_pieces_from_its_offset():
    device, staging, nbytes = piece_copy_ranges(
        1000, [0, A], [[50, 70], [90]], [[10, 20], [30]]
    )
    assert device.tolist() == [50, 70, 90]
    assert staging.tolist() == [1000, 1010, 1000 + A]
    assert nbytes.tolist() == [10, 20, 30]


class _FakeStore:
    """Byte-accurate stand-in for MooncakeDistributedStore (host addresses)."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.calls: list[tuple[str, list[str], list[list[int]], list[list[int]]]] = []
        self.group_ids: list[object] = []

    def register_buffer(self, addr: int, length: int) -> int:
        return 0

    def unregister_buffer(self, addr: int) -> int:
        return 0

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, config):
        self.calls.append(("put", keys, addrs, sizes))
        self.group_ids.append(getattr(config, "group_ids", None))
        for key, key_addrs, key_sizes in zip(keys, addrs, sizes):
            self.objects[key] = b"".join(
                ctypes.string_at(a, n) for a, n in zip(key_addrs, key_sizes)
            )
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        self.calls.append(("get", keys, addrs, sizes))
        results = []
        for key, key_addrs, key_sizes in zip(keys, addrs, sizes):
            data = self.objects.get(key)
            if data is None:
                results.append(OBJECT_NOT_FOUND)
                continue
            offset = 0
            for a, n in zip(key_addrs, key_sizes):
                ctypes.memmove(a, data[offset : offset + n], n)
                offset += n
            results.append(len(data))
        return results


def _cpu_staging(monkeypatch, store: _FakeStore, buffer_bytes: int, log: list):
    """A MooncakeHostStaging whose buffers, stream, events and copies are CPU
    fakes; `log` records the order of stream, event and copy calls."""
    staging = object.__new__(MooncakeHostStaging)
    staging.store_service = MooncakeStoreService(store)
    staging.device = torch.device("cpu")
    staging.buffer_bytes = buffer_bytes
    staging._buffers = [torch.zeros(buffer_bytes, dtype=torch.uint8) for _ in range(2)]
    staging._registered = []
    staging._bound_thread = threading.get_ident()
    staging._stream = MagicMock()
    staging._stream.wait_event.side_effect = lambda e: log.append(("wait", e))
    staging._stream.synchronize.side_effect = lambda: log.append(("drain",))
    staging._events = []
    for i in range(2):
        event = MagicMock()
        event.record.side_effect = lambda s, i=i: log.append(("record", i))
        event.synchronize.side_effect = lambda i=i: log.append(("sync", i))
        staging._events.append(event)

    def fake_batch_memcpy(dsts, srcs, sizes, stream, order):
        assert stream is staging._stream
        log.append(("copy", len(sizes)))
        for d, s, n in zip(dsts.tolist(), srcs.tolist(), sizes.tolist()):
            ctypes.memmove(d, s, n)

    monkeypatch.setattr(host_staging, "batch_memcpy", fake_batch_memcpy)
    return staging


def _staging_ranges(staging):
    return [(b.data_ptr(), b.data_ptr() + b.nbytes) for b in staging._buffers]


def _in_staging(staging, addr: int) -> bool:
    return any(lo <= addr < hi for lo, hi in _staging_ranges(staging))


def _device_pieces(num_keys: int, piece_sizes: list[int]):
    """Fake KV memory plus per-key scattered piece addresses."""
    key_bytes = sum(piece_sizes)
    memory = torch.randint(0, 256, (num_keys * key_bytes * 2,), dtype=torch.uint8)
    base = memory.data_ptr()
    addrs, sizes = [], []
    for k in range(num_keys):
        # Interleave keys so a key's pieces are not adjacent in memory.
        offset, key_addrs = 2 * k * key_bytes, []
        for n in piece_sizes:
            key_addrs.append(base + offset)
            offset += n
        addrs.append(key_addrs)
        sizes.append(list(piece_sizes))
    return memory, addrs, sizes


def _read(addrs: list[int], sizes: list[int]) -> bytes:
    return b"".join(ctypes.string_at(a, n) for a, n in zip(addrs, sizes))


def test_staged_put_then_get_roundtrips_over_several_buffers(monkeypatch):
    store, log = _FakeStore(), []
    staging = _cpu_staging(monkeypatch, store, 2 * A, log)
    memory, addrs, sizes = _device_pieces(5, [A - 44, 44])
    keys = [f"k{i}" for i in range(5)]
    expected = [_read(a, s) for a, s in zip(addrs, sizes)]

    assert staging.put(keys, addrs, sizes, SimpleNamespace()) == [0] * 5
    assert [store.objects[k] for k in keys] == expected
    # Mooncake sees one staging slice per key, never a device address.
    for _, _, call_addrs, call_sizes in store.calls:
        assert all(len(a) == 1 and _in_staging(staging, a[0]) for a in call_addrs)
        assert call_sizes == [[A]] * len(call_addrs)
    assert [len(c[1]) for c in store.calls] == [2, 2, 1]

    memory.zero_()
    store.calls.clear()
    assert staging.get(keys, addrs, sizes) == [A] * 5
    assert [_read(a, s) for a, s in zip(addrs, sizes)] == expected
    assert [len(c[1]) for c in store.calls] == [2, 2, 1]


def test_staged_get_orders_copies_and_buffer_reuse(monkeypatch):
    store, log = _FakeStore(), []
    staging = _cpu_staging(monkeypatch, store, A, log)
    _, addrs, sizes = _device_pieces(3, [A])
    keys = ["a", "b", "c"]
    store.objects = {k: bytes([i]) * A for i, k in enumerate(keys)}
    ready = MagicMock()
    log_get = store.batch_get_into_multi_buffers

    def logged_get(*args):
        log.append(("get",))
        return log_get(*args)

    store.batch_get_into_multi_buffers = logged_get

    staging.get(keys, addrs, sizes, ready)

    assert log == [
        ("wait", ready),
        # Buffer 0, then buffer 1 fill while buffer 0 drains.
        ("sync", 0), ("get",), ("copy", 1), ("record", 0),
        ("sync", 1), ("get",), ("copy", 1), ("record", 1),
        # Buffer 0 is refilled only after its previous copy finished.
        ("sync", 0), ("get",), ("copy", 1), ("record", 0),
        # Nothing is in flight when the load reports back.
        ("drain",),
    ]  # fmt: skip


def test_staged_get_copies_only_found_keys(monkeypatch):
    store, log = _FakeStore(), []
    staging = _cpu_staging(monkeypatch, store, 4 * A, log)
    memory, addrs, sizes = _device_pieces(3, [A])
    memory.fill_(7)
    store.objects = {"a": b"\x01" * A, "c": b"\x03" * A}

    assert staging.get(["a", "b", "c"], addrs, sizes) == [A, OBJECT_NOT_FOUND, A]
    assert _read(addrs[0], sizes[0]) == b"\x01" * A
    assert _read(addrs[1], sizes[1]) == b"\x07" * A
    assert _read(addrs[2], sizes[2]) == b"\x03" * A
    assert ("copy", 2) in log


def test_staged_transfer_moves_an_oversized_key_directly(monkeypatch):
    store, log = _FakeStore(), []
    staging = _cpu_staging(monkeypatch, store, 2 * A, log)
    memory, addrs, sizes = _device_pieces(3, [A, A + 1])
    keys = ["a", "big", "c"]
    expected = [_read(a, s) for a, s in zip(addrs, sizes)]
    # Shrink the outer keys to fit a staging buffer.
    sizes[0], sizes[2] = [A], [A]
    addrs[0], addrs[2] = addrs[0][:1], addrs[2][:1]

    staging.put(keys, addrs, sizes, SimpleNamespace())
    direct = [c for c in store.calls if c[1] == ["big"]]
    assert direct[0][2] == [addrs[1]]
    assert store.objects["big"] == expected[1]

    memory.zero_()
    assert staging.get(keys, addrs, sizes) == [A, 2 * A + 1, A]
    assert _read(addrs[1], sizes[1]) == expected[1]
    assert _read(addrs[0], sizes[0]) == expected[0][:A]


def test_staged_put_splits_group_ids_per_batch(monkeypatch):
    store, log = _FakeStore(), []
    staging = _cpu_staging(monkeypatch, store, A, log)
    _, addrs, sizes = _device_pieces(3, [A])
    config = SimpleNamespace(group_ids=["g0", "g1", "g2"])

    staging.put(["a", "b", "c"], addrs, sizes, config)

    assert store.group_ids == [["g0"], ["g1"], ["g2"]]
    assert config.group_ids == ["g0", "g1", "g2"]


def test_staged_get_finishes_copies_when_the_store_raises(monkeypatch):
    store, log = _FakeStore(), []
    staging = _cpu_staging(monkeypatch, store, A, log)
    _, addrs, sizes = _device_pieces(2, [A])
    store.objects = {"a": b"\x01" * A}
    calls = iter([None, RuntimeError("boom")])
    real_get = store.batch_get_into_multi_buffers

    def flaky_get(*args):
        if (err := next(calls)) is not None:
            raise err
        return real_get(*args)

    store.batch_get_into_multi_buffers = flaky_get
    with pytest.raises(RuntimeError, match="boom"):
        staging.get(["a", "b"], addrs, sizes)
    assert log[-1] == ("drain",)


@pytest.mark.parametrize("op", ["get", "put"])
def test_staged_transfer_drains_the_stream_when_a_copy_raises(monkeypatch, op):
    """A copy that fails half-way may have queued DMA that no event covers."""
    store, log = _FakeStore(), []
    staging = _cpu_staging(monkeypatch, store, A, log)
    _, addrs, sizes = _device_pieces(2, [A])
    store.objects = {k: b"\x01" * A for k in "ab"}
    monkeypatch.setattr(
        host_staging,
        "batch_memcpy",
        MagicMock(side_effect=[None, RuntimeError("boom")]),
    )
    config = SimpleNamespace(group_ids=["g0", "g1"])
    args = (config,) if op == "put" else ()

    with pytest.raises(RuntimeError, match="boom"):
        getattr(staging, op)(["a", "b"], addrs, sizes, *args)

    assert log[-1] == ("drain",)
    assert config.group_ids == ["g0", "g1"]


def test_staged_put_cleans_up_when_the_store_raises(monkeypatch):
    store, log = _FakeStore(), []
    staging = _cpu_staging(monkeypatch, store, A, log)
    _, addrs, sizes = _device_pieces(2, [A])
    config = SimpleNamespace(group_ids=["g0", "g1"])
    store.batch_put_from_multi_buffers = MagicMock(side_effect=RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        staging.put(["a", "b"], addrs, sizes, config)
    assert log[-1] == ("drain",)
    assert config.group_ids == ["g0", "g1"]


@pytest.mark.parametrize("in_flight", [False, True])
def test_worker_close_survives_staging_errors(monkeypatch, in_flight):
    """Every buffer is released despite errors and the store is still closed;
    buffers that a stuck transfer may use are left alone."""
    w = _make_bare_worker()
    store = w.store
    store.unregister_buffer.side_effect = RuntimeError("unregister")
    unpin = MagicMock(side_effect=RuntimeError("unpin"))
    monkeypatch.setattr(host_staging, "unpin_tensor", unpin)
    thread = _make_store_sending_thread(store)
    thread.staging = _cpu_staging(monkeypatch, store, A, [])
    thread.staging.store_service = w.store_service
    thread.staging._registered = [1, 2]
    w.kv_send_thread = thread
    if in_flight:
        thread.request_queue.put(None)
        clock = itertools.count(step=9)
        monkeypatch.setattr(mooncake_store_worker.time, "monotonic", clock.__next__)

    w.close()

    store.close.assert_called_once_with()
    released = 0 if in_flight else 2
    assert store.unregister_buffer.call_count == unpin.call_count == released


def test_recv_thread_loads_through_staging_and_reports_failures():
    store = MagicMock()
    thread = _make_store_recving_thread(store)
    thread.staging = MagicMock()
    thread.staging.get.return_value = [256, -5, -7]
    req = _make_load_req("req-a", [b"a0", b"a1", b"a2"], token_len=48)
    req.load_event = load_event = MagicMock()

    thread._handle_request(req)

    store.batch_get_into_multi_buffers.assert_not_called()
    assert thread.staging.get.call_args.args[3] is load_event
    assert thread.get_and_clear_finished_requests() == {"req-a"}
    assert thread.get_and_clear_block_ids_with_load_errors() == {1, 2}


def test_send_thread_stores_through_staging():
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    replicate_config = SimpleNamespace()
    thread = _make_store_sending_thread(store, replicate_config=replicate_config)
    thread.staging = MagicMock()
    thread.staging.put.return_value = [0, 0]

    _run_store_req(thread, _make_store_req("req-a", [b"a0", b"a1"]))

    store.batch_put_from_multi_buffers.assert_not_called()
    keys, _addrs, _sizes, config = thread.staging.put.call_args.args
    assert len(keys) == 2 and config is replicate_config
    assert list(thread.take_completed_saves().values()) == [1]


def test_start_load_kv_records_one_load_event_per_step():
    w = _make_bare_worker()
    w._load_ready_event = event = MagicMock()
    meta = mooncake_store_worker.MooncakeStoreConnectorMetadata(set(), set())
    reqs = [_make_load_req(f"r{i}", [b"h0", b"h1"], token_len=32) for i in range(2)]
    for req in reqs:
        meta.add_request(req)

    w.start_load_kv(meta)

    event.record.assert_called_once_with()
    assert all(req.load_event is event for req in reqs)


@needs_cuda
def test_staging_roundtrip_and_load_ordering_on_cuda():
    store = _FakeStore()
    staging = MooncakeHostStaging(
        MooncakeStoreService(store), 8 * A, torch.device("cuda", 0)
    )
    try:
        num_keys, pieces = 7, [A, 3 * A // 2]
        kv = torch.randint(
            0, 256, (num_keys * 4 * A,), dtype=torch.uint8, device="cuda"
        )
        base = kv.data_ptr()
        addrs = [[base + 4 * A * k, base + 4 * A * k + 2 * A] for k in range(num_keys)]
        sizes = [list(pieces)] * num_keys
        keys = [f"k{k}" for k in range(num_keys)]
        ref = kv.clone()
        torch.accelerator.synchronize()

        # Transfers run on the connector's own thread, which must bind the
        # device context itself even after another thread used this staging.
        staging.put(keys[:1], addrs[:1], sizes[:1], SimpleNamespace())
        store.calls.clear()
        with ThreadPoolExecutor(1) as pool:
            put = pool.submit(staging.put, keys, addrs, sizes, SimpleNamespace())
            assert put.result() == [0] * num_keys
            assert len(store.calls) == num_keys
            assert all(_in_staging(staging, c[2][0][0]) for c in store.calls)

            # A queued default-stream writer of stale data must land before the
            # staged load, as with Mooncake's legacy-stream cudaMemcpy.
            ready = torch.Event()
            torch.cuda._sleep(50_000_000)
            kv.zero_()
            ready.record()
            results = pool.submit(staging.get, keys, addrs, sizes, ready).result()
        torch.accelerator.synchronize()
        assert results == [sum(pieces)] * num_keys
        for k in range(num_keys):
            for a, n in zip(addrs[k], sizes[k]):
                lo = a - base
                assert torch.equal(kv[lo : lo + n], ref[lo : lo + n])
    finally:
        staging.close()
