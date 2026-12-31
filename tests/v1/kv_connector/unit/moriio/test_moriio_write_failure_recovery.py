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
from types import SimpleNamespace

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    FatalTransferError,
    RemoteAllocInfo,
    TransferError,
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

    def fatal(statuses):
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

    def slow(statuses):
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
