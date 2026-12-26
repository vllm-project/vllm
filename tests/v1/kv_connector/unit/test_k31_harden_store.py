# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[KV-harden] A Mooncake store load that fails (transport retry exceeded,
transfer timeout, lease expired) is a miss: the request is reported failed
with no partial KV kept, its load still reports finished (so it never hangs
in WAITING_FOR_REMOTE_KVS), and it sends no early "loaded" report. A get that
does not return is reported while it runs.
"""

from __future__ import annotations

import logging
import time
from unittest.mock import MagicMock

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    worker as mooncake_store_worker,
)

from .test_mooncake_store_worker import (
    _make_load_req,
    _make_store_recving_thread,
)

# Mooncake error codes seen in A3/A4: -800 TRANSFER_FAIL (RDMA retry
# exceeded), -707 lease expired before the transfer completed, -704 not found.
FAILURE_RESULTS = [
    [-800, -800, -800],
    [256, -707, 256],
    [256, 256, -704],
]


@pytest.mark.parametrize("results", FAILURE_RESULTS)
def test_failed_hma_load_fails_whole_request(results):
    """With HMA the scheduler can only drop a whole request; no block of it
    may be reported loaded."""
    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = results
    thread = _make_store_recving_thread(store, is_hma_required=True)
    notifier = MagicMock()
    thread._load_done = notifier
    req = _make_load_req("req-a", [b"a0", b"a1", b"a2"], token_len=48)
    req.load_seq = 7

    thread._handle_request(req)

    assert thread.get_and_clear_failed_requests() == {"req-a"}
    assert thread.get_and_clear_finished_requests() == {"req-a"}
    # Block-level ids are not used with HMA (not unique across groups).
    assert thread.get_and_clear_block_ids_with_load_errors() == set()
    notifier.notify.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [RuntimeError("transport retry counter exceeded"), TimeoutError("transfer")],
)
def test_get_exception_is_a_failed_load(error):
    store = MagicMock()
    store.batch_get_into_multi_buffers.side_effect = error
    thread = _make_store_recving_thread(store, is_hma_required=True)

    thread._handle_request(_make_load_req("req-a", [b"a0", b"a1"], token_len=32))

    assert thread.get_and_clear_failed_requests() == {"req-a"}
    assert thread.get_and_clear_finished_requests() == {"req-a"}
    assert thread.k31h_get_inflight is None


def test_fence_failure_is_a_failed_load():
    """An early-started load whose fence wait raises still finishes, failed."""
    store = MagicMock()
    thread = _make_store_recving_thread(store, is_hma_required=True)
    req = _make_load_req("req-a", [b"a0", b"a1"], token_len=32)
    req.current_event = MagicMock()
    req.current_event.synchronize.side_effect = RuntimeError("CUDA error")

    thread._handle_request(req)

    store.batch_get_into_multi_buffers.assert_not_called()
    assert thread.get_and_clear_failed_requests() == {"req-a"}
    assert thread.get_and_clear_finished_requests() == {"req-a"}


def test_worker_reports_failure_and_finish_together():
    """get_transfer_results surfaces a failed load in failed_recving and
    finished_recving, which the scheduler turns into recompute or fail."""
    store = MagicMock()
    store.batch_get_into_multi_buffers.return_value = [256, -800]
    thread = _make_store_recving_thread(store, is_hma_required=True)
    thread._handle_request(_make_load_req("req-a", [b"a0", b"a1"], token_len=32))

    w = object.__new__(mooncake_store_worker.MooncakeStoreWorker)
    w._capacity_only = False
    w.can_put = False
    w.load_async = True
    w.kv_recv_threads = [thread]
    w.tp_rank = 0
    res = w.get_transfer_results(set(), None)
    assert res.failed_recving == {"req-a"}
    assert res.finished_recving == {"req-a"}


def test_stuck_get_is_reported(caplog, monkeypatch):
    monkeypatch.setattr(mooncake_store_worker, "_K31H_GET_WARN_S", 30.0)
    thread = _make_store_recving_thread(MagicMock())
    thread.k31h_warn_if_stuck()  # nothing in flight
    thread.k31h_get_inflight = (time.perf_counter() - 5, "req-a")
    with caplog.at_level(logging.WARNING):
        thread.k31h_warn_if_stuck()
    assert "req-a" not in caplog.text
    thread.k31h_get_inflight = (time.perf_counter() - 45, "req-a")
    with caplog.at_level(logging.WARNING):
        thread.k31h_warn_if_stuck()
        thread.k31h_warn_if_stuck()  # rate-limited
    assert caplog.text.count("Mooncake get for request req-a") == 1
