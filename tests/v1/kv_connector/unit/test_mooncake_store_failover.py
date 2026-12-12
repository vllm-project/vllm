# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake store transport robustness: bounded store calls (failover), the
lookup store-call budget and the master check, and the lookup wire format."""

import threading
import time
from unittest.mock import MagicMock

import pytest

from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _make_load_req,
    _make_store_recving_thread,
    _make_store_req,
    _make_store_sending_thread,
    _run_store_req,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    worker as mooncake_store_worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.bounded import (
    StoreCallGuard,
    StoreCallTimeout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    BlobBlockHashes,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    PoolKey,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.selective_lease import (  # noqa: E501
    SelectiveLookupLease,
    lookup_store_timeout,
)

# ----------------------------------------------------------------------------
# StoreCallGuard
# ----------------------------------------------------------------------------


def test_guard_returns_the_call_result():
    guard = StoreCallGuard("t", 1.0)
    try:
        assert guard.call("load_get", lambda a, b: a + b, 2, 3) == 5
        assert not guard.degraded
        assert guard.counters.timeouts == 0
    finally:
        guard.shutdown()


def test_guard_times_out_degrades_and_reports_late_completion():
    release = threading.Event()
    late: list[tuple[str, list[str], BaseException | None]] = []
    late_done = threading.Event()

    def on_late(op, keys, error):
        late.append((op, list(keys), error))
        late_done.set()

    guard = StoreCallGuard("t", 0.05, on_late=on_late)
    try:
        with pytest.raises(StoreCallTimeout):
            guard.call("save_put", release.wait, keys=["k0", "k1"])
        assert guard.degraded
        assert guard.counters.timeouts == 1
        # While the stuck call is out, every further call fails fast.
        with pytest.raises(StoreCallTimeout, match="degraded"):
            guard.call("save_put", lambda: 0)
        assert guard.counters.degraded_skips == 1

        release.set()
        assert late_done.wait(5)
        assert late == [("save_put", ["k0", "k1"], None)]
        assert guard.counters.late_completions == 1
        assert guard.counters.late_gets == 0
        assert not guard.degraded
        assert guard.call("save_put", lambda: 7) == 7
    finally:
        release.set()
        guard.shutdown()


def test_guard_counts_late_gets():
    release = threading.Event()
    done = threading.Event()
    guard = StoreCallGuard("t", 0.05, on_late=lambda *_: done.set())
    try:
        with pytest.raises(StoreCallTimeout):
            guard.call("load_get", release.wait)
        release.set()
        assert done.wait(5)
        assert guard.counters.late_gets == 1
    finally:
        release.set()
        guard.shutdown()


def test_guard_rejects_non_positive_timeout():
    with pytest.raises(ValueError):
        StoreCallGuard("t", 0)


def test_guarded_load_timeout_is_a_failed_load():
    """A get that does not return in time fails the request (recompute)
    instead of hanging it."""
    release = threading.Event()
    store = MagicMock()
    store.batch_get_into_multi_buffers.side_effect = lambda *a: (
        release.wait(5),
        [0],
    )[1]
    thread = _make_store_recving_thread(store)
    thread.store_guard = StoreCallGuard("recv", 0.05)
    try:
        thread._handle_request(
            _make_load_req("req-a", [b"h0"], token_len=16, vllm_cached_tokens=0)
        )
        assert thread.get_and_clear_failed_requests() == {"req-a"}
        assert thread.get_and_clear_finished_requests() == {"req-a"}
    finally:
        release.set()
        thread.store_guard.shutdown()


def test_guarded_put_timeout_drops_the_put_and_removes_late_keys():
    release = threading.Event()
    removed = threading.Event()
    store = MagicMock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)

    def slow_put(keys, *_args):
        release.wait(5)
        return [0] * len(keys)

    store.batch_put_from_multi_buffers.side_effect = slow_put
    store.batch_remove.side_effect = lambda keys: (removed.set(), [0] * len(keys))[1]
    thread = _make_store_sending_thread(store)
    worker = object.__new__(mooncake_store_worker.MooncakeStoreWorker)
    worker._store_op_failover = True
    worker._store_op_timeout_s = 0.05
    thread.store_guard = worker._make_store_guard("send", thread)
    assert thread.store_guard is not None
    try:
        req = _make_store_req("req-a", [b"h0", b"h1"])
        _run_store_req(thread, req)
        # The put timed out: the job finished without advancing the offset.
        assert thread.take_completed_saves() == {req.store_job_id: 1}
        assert "req-a" not in thread._saved_offset
        release.set()
        assert removed.wait(5)
        removed_keys = store.batch_remove.call_args[0][0]
        assert removed_keys == store.batch_put_from_multi_buffers.call_args[0][0]
    finally:
        release.set()
        thread.store_guard.shutdown()


def test_worker_builds_no_guard_by_default():
    worker = object.__new__(mooncake_store_worker.MooncakeStoreWorker)
    assert worker._make_store_guard("send", MagicMock()) is None


# ----------------------------------------------------------------------------
# Selective lease: store-call budget and master check
# ----------------------------------------------------------------------------


def test_lookup_store_timeout_is_unset_by_default():
    assert lookup_store_timeout({}) is None


def test_lookup_store_timeout_must_end_before_the_lookup_timeout():
    assert lookup_store_timeout(
        {"lookup_store_timeout_s": 5, "lookup_timeout_s": 10}
    ) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        lookup_store_timeout({"lookup_store_timeout_s": 2})  # default limit 1 s
    with pytest.raises(ValueError):
        lookup_store_timeout({"lookup_store_timeout_s": 0, "lookup_timeout_s": 10})


def _lease(store, timeout_s=None) -> SelectiveLookupLease:
    return SelectiveLookupLease(store, [], [], [], MagicMock(), timeout_s=timeout_s)


def test_check_master_accepts_a_lease_free_probe():
    store = MagicMock()
    store.batch_probe_key.return_value = [0]
    _lease(store).check_master()


@pytest.mark.parametrize("result", [[-1], [], [0, 0]])
def test_check_master_rejects_error_results(result):
    store = MagicMock()
    store.batch_probe_key.return_value = result
    with pytest.raises(RuntimeError, match="0.3.14"):
        _lease(store).check_master()


def test_check_master_rejects_a_raising_master():
    store = MagicMock()
    store.batch_probe_key.side_effect = RuntimeError("unknown rpc")
    with pytest.raises(RuntimeError, match="did not answer"):
        _lease(store).check_master()


def test_lookup_budget_bounds_probe_and_lease_together():
    """The probe starts the budget; a probe that eats it fails later calls
    fast instead of queueing them behind the lookup server's thread."""
    store = MagicMock()
    store.batch_probe_key.side_effect = lambda keys: (time.sleep(0.2), [1])[1]
    lease = _lease(store, timeout_s=0.05)
    try:
        with pytest.raises(StoreCallTimeout):
            lease.probe(["k"])
        with pytest.raises(StoreCallTimeout):
            lease._call("lookup_lease", store.batch_is_exist, ["k"])
        store.batch_is_exist.assert_not_called()
    finally:
        lease.close()


# ----------------------------------------------------------------------------
# Wire format and batched key build
# ----------------------------------------------------------------------------


def test_blob_hashes_hex_and_bytes_match_per_hash_conversion():
    raw = bytes(range(40))
    hashes = BlobBlockHashes(memoryview(raw), 8)
    hexes, raws = hashes.hex_and_bytes(1, 4)
    assert raws == [bytes(hashes[i]) for i in range(1, 4)]
    assert hexes == [hashes[i].hex() for i in range(1, 4)]
    assert hashes.hex_and_bytes(4, 9) == ([hashes[4].hex()], [bytes(hashes[4])])
    assert hashes.hex_and_bytes(3, 3) == ([], [])


def test_hash_units_match_per_hash_conversion():
    raw = bytes(range(40))
    blob = BlobBlockHashes(memoryview(raw), 8)
    for ids in ([0, 1, 2], [1, 3], [4]):
        hexes, raws = mooncake_store_worker._hash_units(blob, ids)
        assert raws == [bytes(blob[i]) for i in ids]
        assert hexes == [blob[i].hex() for i in ids]


def test_build_key_strings_is_hash_major():
    assert PoolKey.build_key_strings(["p0", "p1"], ["a", "b"]) == [
        PoolKey.build_key_string("p0", "a"),
        PoolKey.build_key_string("p1", "a"),
        PoolKey.build_key_string("p0", "b"),
        PoolKey.build_key_string("p1", "b"),
    ]
