# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""WRITE recovery after a definitive transport failure.

A queue pair that died (idle timeout, peer restart, SQ-full wedge) flushes
every posted work request. The producer must then (a) tell the consumer the
transfer failed instead of leaving the request waiting for a write_done that
cannot arrive, and (b) drop the peer's cached sessions so the next request
re-handshakes. A mere timeout must do neither: a late write may still land.
"""

import threading
import time
from types import SimpleNamespace

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    FatalTransferError,
    RemoteAllocInfo,
    TransferError,
    WriteTask,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector import (
    MoRIIOConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
    MoRIIOWriter,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


class FakeStatus:
    """Mirrors the mori TransferStatus surface the wrapper uses."""

    def __init__(self, state: str = "in_progress", message: str = ""):
        self.state = state
        self.message = message

    def Succeeded(self) -> bool:
        return self.state == "success"

    def Failed(self) -> bool:
        return self.state == "failed"

    def Message(self) -> str:
        return self.message

    def Code(self) -> str:
        return self.state


def _wrapper(transfer_timeout=5.0):
    wrapper = MoRIIOWrapper(transfer_timeout=transfer_timeout)
    wrapper.moriio_engine = SimpleNamespace(allocate_transfer_uid=lambda: 1)
    return wrapper


def test_all_failed_batch_is_fatal():
    wrapper = _wrapper(transfer_timeout=0.05)
    statuses = [
        FakeStatus("failed", "Work Request Flushed Error"),
        FakeStatus("failed", "Work Request Flushed Error"),
    ]
    with pytest.raises(FatalTransferError, match="Work Request Flushed"):
        wrapper.waiting_for_transfer_complete(statuses)


def test_mixed_failed_and_pending_batch_is_not_fatal():
    """A pending status may still complete and land: no consumer notification
    may be built on it, so the error stays a plain TransferError."""
    wrapper = _wrapper(transfer_timeout=0.05)
    statuses = [FakeStatus("failed", "Work Request Flushed Error"), FakeStatus()]
    with pytest.raises(TransferError) as excinfo:
        wrapper.waiting_for_transfer_complete(statuses)
    assert not isinstance(excinfo.value, FatalTransferError)


def test_pure_timeout_is_not_fatal():
    wrapper = _wrapper(transfer_timeout=0.05)
    with pytest.raises(TransferError) as excinfo:
        wrapper.waiting_for_transfer_complete([FakeStatus()])
    assert not isinstance(excinfo.value, FatalTransferError)


def _setup_writer():
    notifications, invalidations, deregistrations = [], [], []
    wrapper = _wrapper()
    wrapper.local_memory_registered = True
    wrapper.send_notify = lambda tid, host, port, message_type, **kw: (
        notifications.append((tid, message_type))
    )
    wrapper.deregister_remote_engine = deregistrations.append

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    vars(worker).update(
        world_size=1,
        tp_rank=0,
        pp_rank=0,
        pp_size=1,
        moriio_wrapper=wrapper,
        moriio_config=SimpleNamespace(defer_timeout=60),
        is_producer=True,
        _handshake_lock=threading.RLock(),
        built_write_session={},
        _remote_agents={"10.0.0.2:6301": {"agent-decode-0"}},
        write_ready_flags={"10.0.0.2:6301": True},
        load_ready_flag={},
        layer_name_to_remote_kv_cache_metadata={},
        remote_moriio_metadata={
            "10.0.0.2:6301": SimpleNamespace(agent_metadata=b"packed-decode-engine")
        },
        _invalidate_peer=lambda engine_id: invalidations.append(engine_id),
    )
    writer = MoRIIOWriter(worker)
    vars(writer).update(ensure_worker_started=lambda: None)

    allocation = RemoteAllocInfo([[2]])
    allocation.writes_done = 1
    allocation.writes_expected = 1
    allocation.completion_request_id = "request"
    allocation.dst_engine_id = "10.0.0.2:6301"
    allocation.completion_remote_ip = "10.0.0.2"
    allocation.completion_notify_port = 7000
    wrapper.done_remote_allocate_req_dict["transfer"] = allocation
    return SimpleNamespace(
        worker=worker,
        writer=writer,
        wrapper=wrapper,
        allocation=allocation,
        notifications=notifications,
        invalidations=invalidations,
        deregistrations=deregistrations,
    )


def test_fatal_write_failure_notifies_consumer_and_invalidates_peer():
    h = _setup_writer()

    def fatal(statuses, fail_fast=True):
        raise FatalTransferError("MoRIIO batch wait failed: Work Request Flushed")

    h.wrapper.waiting_for_transfer_complete = fatal
    h.writer._finalize_if_complete("transfer", h.allocation)

    assert h.notifications == [("transfer", "write_failed")]
    assert h.invalidations == ["10.0.0.2:6301"]
    assert [ack.transfer_id for ack in h.wrapper.done_req_ids] == ["transfer"]
    # The transfer is terminal: a late ACK or duplicate finalize is a no-op.
    h.writer._finalize_if_complete("transfer", h.allocation)
    assert h.notifications == [("transfer", "write_failed")]
    assert h.wrapper._is_transfer_terminal_locked("transfer")
    assert "transfer" not in h.wrapper.done_remote_allocate_req_dict


def test_write_timeout_keeps_current_behaviour():
    """A timed-out write may still complete and land in the consumer's
    blocks: no write_failed, no peer invalidation, and the error still
    reaches the write worker loop's handler."""
    h = _setup_writer()

    def slow(statuses, fail_fast=True):
        raise TransferError("RDMA transfer timed out after 5s")

    h.wrapper.waiting_for_transfer_complete = slow
    with pytest.raises(TransferError):
        h.writer._finalize_if_complete("transfer", h.allocation)

    assert h.notifications == []
    assert h.invalidations == []
    assert not h.wrapper.done_req_ids
    assert not h.wrapper._is_transfer_terminal_locked("transfer")


def test_invalidate_peer_evicts_only_that_peer():
    h = _setup_writer()
    # Drop the lambda stub; exercise the real invalidation.
    del vars(h.worker)["_invalidate_peer"]
    worker = h.worker
    # A second peer whose engine id is a prefix of the first one's.
    worker.built_write_session = {
        "10.0.0.2:6301": ["session-base"],
        "10.0.0.2:6301_dp0": ["session-dp0"],
        "10.0.0.2:6301_dp0_tp3": ["session-tp3"],
        "10.0.0.2:63010": ["session-prefix-collision"],
    }
    worker.layer_name_to_remote_kv_cache_metadata = {
        "10.0.0.2:6301_dp0": {"layer": []},
        "10.0.0.2:63010": {"layer": []},
    }
    worker._remote_agents["10.0.0.2:6301_dp0"] = {"agent-decode-dp0"}
    worker._remote_agents["10.0.0.2:63010"] = {"agent-collision"}
    worker.write_ready_flags["10.0.0.2:6301_dp0"] = True
    worker.write_ready_flags["10.0.0.2:63010"] = True

    worker._invalidate_peer("10.0.0.2:6301")

    assert set(worker.built_write_session) == {"10.0.0.2:63010"}
    assert set(worker.layer_name_to_remote_kv_cache_metadata) == {"10.0.0.2:63010"}
    assert set(worker._remote_agents) == {"10.0.0.2:63010"}
    assert set(worker.write_ready_flags) == {"10.0.0.2:63010"}
    assert set(worker.remote_moriio_metadata) == set()
    assert set(worker.load_ready_flag) == set()
    # The peer's registered MoRI engines were deregistered exactly once each.
    assert h.deregistrations == [b"packed-decode-engine"]


# --- a peer invalidated while other requests for it are still queued ------


def _setup_invalidated_peer():
    """A writer whose peer's cached handshake state was just dropped.

    After _invalidate_peer the per-peer session metadata is gone, so the real
    _get_built_session raises KeyError for any task still queued for that peer.
    """
    notifications = []
    wrapper = _wrapper(transfer_timeout=5.0)
    wrapper.local_memory_registered = True
    wrapper.send_notify = lambda tid, host, port, message_type, **kw: (
        notifications.append((tid, message_type))
    )
    vars(wrapper).update(async_wait_reqid=lambda: None)

    def invalidated(engine_id):
        raise KeyError(f"{engine_id}_dp0_tp0")

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    vars(worker).update(
        world_size=1,
        tp_rank=0,
        pp_rank=0,
        pp_size=1,
        moriio_wrapper=wrapper,
        moriio_config=SimpleNamespace(defer_timeout=60),
        is_producer=True,
        get_engine_name_with_dp=lambda engine, dp: f"{engine}_dp{dp}",
        _is_mamba_layer=lambda layer: False,
        _get_built_session=invalidated,
        remote_moriio_metadata={},
    )
    writer = MoRIIOWriter(worker)
    vars(writer).update(ensure_worker_started=lambda: None)
    return SimpleNamespace(
        worker=worker, writer=writer, wrapper=wrapper, notifications=notifications
    )


def _deferred_task(writer, transfer_id, request_id):
    task = WriteTask(
        request_id,
        transfer_id,
        "10.0.0.2:6301",
        [[1]],
        None,
        "layer",
        SimpleNamespace(synchronize=lambda: None),
        7000,
        "10.0.0.2",
    )
    allocation = RemoteAllocInfo([[2]])
    allocation.completion_request_id = request_id
    allocation.dst_engine_id = "10.0.0.2:6301"
    allocation.completion_remote_ip = "10.0.0.2"
    allocation.completion_notify_port = 7000
    writer.worker.moriio_wrapper.done_remote_allocate_req_dict[transfer_id] = allocation
    return task


def test_deferred_tasks_fail_cleanly_after_peer_invalidation():
    """Two deferred write tasks on one peer, the peer invalidated in between:
    the second must send write_failed (fail the consumer's request) instead of
    only releasing its source blocks, which left the consumer waiting in its
    deferred queue."""
    h = _setup_invalidated_peer()
    t1 = _deferred_task(h.writer, "transfer-1", "request-1")
    t2 = _deferred_task(h.writer, "transfer-2", "request-2")
    h.writer._deferred_tasks = [t1, t2]

    h.writer._process_deferred_tasks()

    assert sorted(h.notifications) == [
        ("transfer-1", "write_failed"),
        ("transfer-2", "write_failed"),
    ]
    assert sorted(ack.transfer_id for ack in h.wrapper.done_req_ids) == [
        "transfer-1",
        "transfer-2",
    ]
    assert h.writer._deferred_tasks == []


def test_finalize_waits_for_pending_before_classifying():
    """A batch with one failed and one still-pending work request is not yet
    terminal: _finalize_if_complete must wait for the pending one (fail_fast
    False) so the FatalTransferError path -- and with it the consumer
    notification -- is reachable instead of a silent mark-done."""
    h = _setup_writer()
    seen = {}

    def classify(statuses, fail_fast=True):
        seen["fail_fast"] = fail_fast
        raise FatalTransferError("MoRIIO batch wait failed: Work Request Flushed")

    h.wrapper.waiting_for_transfer_complete = classify
    h.writer._finalize_if_complete("transfer", h.allocation)

    assert seen["fail_fast"] is False
    assert h.notifications == [("transfer", "write_failed")]
    assert h.invalidations == ["10.0.0.2:6301"]


def test_mixed_batch_that_settles_is_fatal():
    """SQ full: one post failed, the sibling writes were still in flight. Once
    they settle the batch is terminal with a failure and the recovery runs."""
    wrapper = _wrapper(transfer_timeout=0.5)
    failed = FakeStatus("failed", "SQ full (batch)")
    settling = _SettlingStatus(delay=0.02, message="SQ full (batch)")

    with pytest.raises(FatalTransferError, match="SQ full"):
        wrapper.waiting_for_transfer_complete([failed, settling], fail_fast=False)


class _SettlingStatus(FakeStatus):
    """Pending until `delay`, then failed."""

    def __init__(self, delay: float, message: str = ""):
        super().__init__("in_progress", message)
        self._until = time.monotonic() + delay

    def Failed(self) -> bool:
        return time.monotonic() >= self._until


# --- DeepSeek MI300X validation (2026-12-31): mixed batch, settle vs deadline ----


def test_mixed_batch_pending_past_deadline_stays_non_fatal():
    """One ERR_RDMA_OP plus one work request that never settles: when the
    deadline passes the batch still holds a pending read of the consumer's
    blocks -- a late write may land -- so the error stays a plain
    TransferError (no consumer notification, no peer teardown), as before."""
    wrapper = _wrapper(transfer_timeout=0.05)
    statuses = [FakeStatus("failed", "Work Request Flushed Error"), FakeStatus()]
    with pytest.raises(TransferError) as excinfo:
        wrapper.waiting_for_transfer_complete(statuses, fail_fast=False)
    assert not isinstance(excinfo.value, FatalTransferError)


def test_finalize_mixed_batch_that_settles_notifies_consumer():
    """End-to-end: one ERR_RDMA_OP + one in-flight WRITE that then flushes.
    _finalize_if_complete waits for the pending one (fail_fast=False), the
    batch is terminal with a failure, and the consumer is told once."""
    h = _setup_writer()
    h.wrapper.waiting_for_transfer_complete = lambda statuses, fail_fast=True: (
        MoRIIOWrapper.waiting_for_transfer_complete(
            h.wrapper, statuses, fail_fast=fail_fast
        )
    )
    h.allocation.transfer_statuses = [
        FakeStatus("failed", "Work Request Flushed Error"),
        _SettlingStatus(delay=0.02, message="Work Request Flushed Error"),
    ]

    h.writer._finalize_if_complete("transfer", h.allocation)

    assert h.notifications == [("transfer", "write_failed")]
    assert h.invalidations == ["10.0.0.2:6301"]
    assert [ack.transfer_id for ack in h.wrapper.done_req_ids] == ["transfer"]
