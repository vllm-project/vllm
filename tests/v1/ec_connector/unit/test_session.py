# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ProducerXfer, ProducerSession, ConsumerXfer, ConsumerSession."""

import time
from unittest.mock import MagicMock

import msgspec
import pytest

from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
    XferAck,
    XferReq,
    XferStatus,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler.embedding_cache import (
    EmbeddingCache,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.session import (
    _CONSUMER_QUARANTINE_TIMEOUT_S,
    PRODUCER_PIN_LEASE_S,
    ConsumerSession,
    ConsumerXfer,
    ProducerSession,
    ProducerXfer,
    XferState,
)

# ── helpers ───────────────────────────────────────────────────────────────────


def _make_data(xfer_state: str = "PROC") -> MagicMock:
    data = MagicMock()
    data.check_xfer_state.return_value = xfer_state
    data.post_read.return_value = 99
    # Releasing a handle ends its transfer (the DataTransport default).
    data.xfer_in_flight.return_value = False
    return data


def _ok_ack(
    mm_hash: str = "h1",
    session_id: str = "sess-1",
    src_indices: list | None = None,
    request_id: int = 1,
) -> XferAck:
    return XferAck(
        mm_hash=mm_hash,
        status=XferStatus.OK,
        session_id=session_id,
        request_id=request_id,
        src_block_indices=src_indices or [0, 1],
        agent_metadata=b"meta",
        mem_descriptor=b"desc",
    )


def _xfer(
    data: MagicMock | None = None,
    deadline: float | None = None,
    consumer_session_id: str = "sess-1",
    request_id: int = 1,
    lease_deadline: float | None = None,
) -> ConsumerXfer:
    return ConsumerXfer(
        mm_hash="h1",
        block_indices=[10, 11],
        addr=("host", 1234),
        deadline=deadline if deadline is not None else time.monotonic() + 60,
        data=data or _make_data(),
        consumer_session_id=consumer_session_id,
        request_id=request_id,
        lease_deadline=(
            lease_deadline
            if lease_deadline is not None
            else time.monotonic() + PRODUCER_PIN_LEASE_S
        ),
    )


def _started(
    data: MagicMock | None = None, deadline: float | None = None
) -> ConsumerXfer:
    """ConsumerXfer that has already received an OK XferAck."""
    x = _xfer(data, deadline)
    x.handle_ack(_ok_ack(session_id="sess-1", src_indices=[5, 6]), agent_name="agent-1")
    return x


# ── ProducerXfer ──────────────────────────────────────────────────────────────


def test_producer_xfer_not_expired_before_deadline():
    x = ProducerXfer("h1", [0, 1], deadline=time.monotonic() + 60)
    assert not x.is_expired()


def test_producer_xfer_expired_after_deadline():
    x = ProducerXfer("h1", [0, 1], deadline=time.monotonic() - 1)
    assert x.is_expired()


# ── ProducerSession ───────────────────────────────────────────────────────────


def _xfer_req(
    mm_hash: str = "h1", session_id: str = "sess-1", request_id: int = 1
) -> XferReq:
    return XferReq(
        mm_hash=mm_hash,
        compatibility_hash="hash-abc",
        session_id=session_id,
        request_id=request_id,
    )


def _make_producer_session(
    cache: EmbeddingCache | None = None,
    data: MagicMock | None = None,
    transport: MagicMock | None = None,
) -> ProducerSession:
    data = data or _make_data()
    data.get_agent_metadata.return_value = b"meta"
    data.get_mem_descriptor.return_value = b"desc"
    return ProducerSession(
        transport=transport or MagicMock(),
        data=data,
        cache=cache or EmbeddingCache(num_blocks=8),
        compat_hash="hash-abc",
    )


def test_producer_session_grant_pins_ready_entry_and_returns_blocks():
    cache = EmbeddingCache(num_blocks=8)
    cache.alloc("h1", 2)
    cache.mark_ready("h1")
    s = _make_producer_session(cache)

    ack = s._grant_or_nack(_xfer_req(mm_hash="h1"))

    assert ack.status == XferStatus.OK
    entry = cache.get("h1")
    assert entry is not None
    assert not entry.evictable  # pinned by the grant
    assert list(ack.src_block_indices) == list(entry.block_ids)


def test_partial_prefill_early_read_checks_shape_before_grant():
    cache = EmbeddingCache(num_blocks=8)
    s = _make_producer_session(cache)
    req = _xfer_req()
    req.expected_shape = (2, 32)
    assert s._grant_or_nack(req).status == XferStatus.NACK_NOT_READY
    entry = cache.alloc("h1", 2, (2, 16))
    cache.mark_ready("h1")
    assert s._grant_or_nack(req).status == XferStatus.NACK_INCOMPAT
    assert entry is not None and entry.evictable
    req.expected_shape = (2, 16)
    assert s._grant_or_nack(req).status == XferStatus.OK


def test_producer_session_grant_nacks_missing_entry():
    s = _make_producer_session()
    ack = s._grant_or_nack(_xfer_req(mm_hash="nope"))
    assert ack.status == XferStatus.NACK_MISSING


def test_producer_session_grant_nacks_not_ready_entry_as_retryable():
    """An announced entry whose save is still in flight is distinguished from a
    miss, so the consumer retries instead of falling back to local compute."""
    cache = EmbeddingCache(num_blocks=8)
    cache.alloc("h1", 2)  # not ready
    s = _make_producer_session(cache)
    ack = s._grant_or_nack(_xfer_req(mm_hash="h1"))
    assert ack.status == XferStatus.NACK_NOT_READY


def test_producer_session_grant_nacks_version_mismatch():
    cache = EmbeddingCache(num_blocks=8)
    cache.alloc("h1", 2)
    cache.mark_ready("h1")
    s = _make_producer_session(cache)
    req = XferReq(
        mm_hash="h1",
        compatibility_hash="hash-abc",
        session_id="sess-1",
        connector_version=-1,
    )

    ack = s._grant_or_nack(req)

    assert ack.status == XferStatus.NACK_VERSION
    entry = cache.get("h1")
    assert entry is not None
    assert entry.evictable  # nothing was pinned


def test_producer_session_grant_nacks_compat_hash_mismatch():
    cache = EmbeddingCache(num_blocks=8)
    cache.alloc("h1", 2)
    cache.mark_ready("h1")
    s = _make_producer_session(cache)
    req = XferReq(mm_hash="h1", compatibility_hash="wrong-hash", session_id="sess-1")

    ack = s._grant_or_nack(req)

    assert ack.status == XferStatus.NACK_INCOMPAT
    entry = cache.get("h1")
    assert entry is not None
    assert entry.evictable  # nothing was pinned


def test_producer_session_notif_unpins_via_cache():
    cache = EmbeddingCache(num_blocks=8)
    cache.alloc("h1", 2)
    cache.mark_ready("h1")
    data = _make_data()
    s = _make_producer_session(cache, data)
    s._grant_or_nack(_xfer_req(mm_hash="h1", session_id="sess-1", request_id=1))
    entry = cache.get("h1")
    assert entry is not None
    assert not entry.evictable  # pinned
    assert s.has_in_flight()

    data.get_new_notifs.return_value = {"agent": [b"sess-1:1:h1"]}
    s._drain_notifs()

    assert entry.evictable  # unpinned via cache
    assert s._active_xfers == {}
    assert not s.has_in_flight()


def test_producer_session_sweep_timeouts_unpins_via_cache():
    cache = EmbeddingCache(num_blocks=8)
    cache.alloc("h1", 2)
    cache.mark_ready("h1")
    s = _make_producer_session(cache)
    s._grant_or_nack(_xfer_req(mm_hash="h1", session_id="sess-1", request_id=1))
    key = next(iter(s._active_xfers))
    s._active_xfers[key][0].deadline = time.monotonic() - 1

    s._sweep_timeouts()

    entry = cache.get("h1")
    assert entry is not None
    assert entry.evictable
    assert s._active_xfers == {}


def test_producer_session_same_step_late_notif_does_not_unpin_new_grant():
    """A pending completion notif from READ #1 must settle grant #1 before
    grant #2 is recorded, keeping the blocks pinned while READ #2 runs."""
    import msgspec

    cache = EmbeddingCache(num_blocks=2)
    cache.alloc("imgA", 2)
    cache.mark_ready("imgA")
    data = _make_data()
    s = _make_producer_session(cache, data)

    # Grant #1 for imgA.
    ack1 = s._grant_or_nack(
        _xfer_req(mm_hash="imgA", session_id="sess-1", request_id=1)
    )
    assert ack1.status == XferStatus.OK
    assert ack1.request_id == 1

    # Consumer finishes READ #1, evicts locally, and requests imgA again before
    # the producer has drained READ #1's completion notification.
    data.get_new_notifs.return_value = {"agent": [b"sess-1:1:imgA"]}
    req2_raw = msgspec.msgpack.encode(
        _xfer_req(mm_hash="imgA", session_id="sess-1", request_id=2)
    )
    s.poll([(b"peer-1", req2_raw)])

    entry = cache.get("imgA")
    assert entry is not None
    assert not entry.evictable  # grant #2 is still pinned
    # Cache is full (2/2 blocks); imgA must not be evictable for imgB.
    assert cache.alloc("imgB", 2) is None

    # Grant #2's completion notification unpins imgA.
    data.get_new_notifs.return_value = {"agent": [b"sess-1:2:imgA"]}
    s.poll([])
    assert entry.evictable
    assert s._active_xfers == {}


def test_producer_session_late_notif_after_expired_grant_does_not_unpin_new_grant(
    monkeypatch,
):
    """If grant #1 expires and is swept before its READ completes, its late
    completion notification must not settle grant #2 for the same image."""
    import msgspec

    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    cache = EmbeddingCache(num_blocks=2)
    cache.alloc("imgA", 2)
    cache.mark_ready("imgA")
    data = _make_data()
    data.get_new_notifs.return_value = {}
    s = _make_producer_session(cache, data)

    # Grant #1 expires and is swept.
    s.poll(
        [
            (
                b"peer-1",
                msgspec.msgpack.encode(
                    _xfer_req(mm_hash="imgA", session_id="sess-1", request_id=1)
                ),
            )
        ]
    )
    now[0] = 1031.0
    s.poll([])
    entry = cache.get("imgA")
    assert entry is not None
    assert entry.evictable

    # Grant #2 is issued for the same (session_id, mm_hash) with request_id=2.
    s.poll(
        [
            (
                b"peer-1",
                msgspec.msgpack.encode(
                    _xfer_req(mm_hash="imgA", session_id="sess-1", request_id=2)
                ),
            )
        ]
    )
    assert not entry.evictable

    # Late completion notification from expired grant #1 must be ignored.
    data.get_new_notifs.return_value = {"agent": [b"sess-1:1:imgA"]}
    s.poll([])
    assert not entry.evictable
    assert cache.alloc("imgB", 2) is None

    # Only grant #2's notification unpins imgA.
    data.get_new_notifs.return_value = {"agent": [b"sess-1:2:imgA"]}
    s.poll([])
    assert entry.evictable
    assert s._active_xfers == {}


def test_producer_session_out_of_order_completions_settle_exact_grant():
    """Out-of-order completion notifications must settle only the matching
    grant so the still-running READ remains pinned."""
    import msgspec

    cache = EmbeddingCache(num_blocks=2)
    cache.alloc("imgA", 2)
    cache.mark_ready("imgA")
    data = _make_data()
    data.get_new_notifs.return_value = {}
    s = _make_producer_session(cache, data)

    s.poll(
        [
            (
                b"peer-1",
                msgspec.msgpack.encode(
                    _xfer_req(mm_hash="imgA", session_id="sess-1", request_id=1)
                ),
            ),
            (
                b"peer-1",
                msgspec.msgpack.encode(
                    _xfer_req(mm_hash="imgA", session_id="sess-1", request_id=2)
                ),
            ),
        ]
    )
    entry = cache.get("imgA")
    assert entry is not None
    assert "sess-1:1:imgA" in s._active_xfers
    assert "sess-1:2:imgA" in s._active_xfers

    # Grant #2 completes before Grant #1.
    data.get_new_notifs.return_value = {"agent": [b"sess-1:2:imgA"]}
    s.poll([])
    assert "sess-1:2:imgA" not in s._active_xfers
    assert "sess-1:1:imgA" in s._active_xfers
    assert not entry.evictable
    assert cache.alloc("imgB", 2) is None

    # Grant #1 completes afterwards.
    data.get_new_notifs.return_value = {"agent": [b"sess-1:1:imgA"]}
    s.poll([])
    assert entry.evictable
    assert s._active_xfers == {}

    # Extra spurious notification is a safe no-op.
    data.get_new_notifs.return_value = {"agent": [b"sess-1:1:imgA"]}
    s.poll([])
    assert entry.evictable


def test_producer_session_sweep_expires_overlapping_grants_individually(monkeypatch):
    """Expiring an older grant must not drop a newer active grant for the same key."""
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    cache = EmbeddingCache(num_blocks=4)
    cache.alloc("imgA", 2)
    cache.mark_ready("imgA")
    s = _make_producer_session(cache)

    # Grant #1 at t=1000 (deadline=1030).
    assert (
        s._grant_or_nack(_xfer_req(mm_hash="imgA", request_id=1)).status
        == XferStatus.OK
    )
    # Grant #2 at t=1020 (deadline=1050).
    now[0] = 1020.0
    assert (
        s._grant_or_nack(_xfer_req(mm_hash="imgA", request_id=2)).status
        == XferStatus.OK
    )
    entry = cache.get("imgA")
    assert entry is not None
    assert "sess-1:1:imgA" in s._active_xfers
    assert "sess-1:2:imgA" in s._active_xfers
    assert entry._pin_count == 2

    # At t=1031, only grant #1 has expired; grant #2 must stay pinned.
    now[0] = 1031.0
    s._sweep_timeouts()
    assert not entry.evictable
    assert "sess-1:1:imgA" not in s._active_xfers
    assert "sess-1:2:imgA" in s._active_xfers
    assert entry._pin_count == 1

    # At t=1051, grant #2 expires too and imgA becomes evictable.
    now[0] = 1051.0
    s._sweep_timeouts()
    assert entry.evictable
    assert s._active_xfers == {}


def test_producer_session_close_unpins_all_overlapping_grants():
    cache = EmbeddingCache(num_blocks=4)
    cache.alloc("imgA", 2)
    cache.mark_ready("imgA")
    s = _make_producer_session(cache)

    s._grant_or_nack(_xfer_req(mm_hash="imgA", request_id=1))
    s._grant_or_nack(_xfer_req(mm_hash="imgA", request_id=2))
    entry = cache.get("imgA")
    assert entry is not None
    assert not entry.evictable

    s.close()
    assert entry.evictable
    assert s._active_xfers == {}


def test_producer_session_stop_granting_drains_existing_and_nacks_new():
    """A new read arriving as an existing one completes is refused."""
    cache = EmbeddingCache(num_blocks=8)
    for h in ("h1", "h2"):
        cache.alloc(h, 2)
        cache.mark_ready(h)
    data = _make_data()
    transport = MagicMock()
    s = _make_producer_session(cache, data, transport)
    assert s._grant_or_nack(_xfer_req("h1", "sess-1")).status == XferStatus.OK

    s.stop_granting()
    data.get_new_notifs.return_value = {"agent": [b"sess-1:1:h1"]}
    req = msgspec.msgpack.encode(_xfer_req("h2", "sess-2", request_id=2))
    s.poll([(b"peer", req)])

    (_, payload), _ = transport.send.call_args
    ack = msgspec.msgpack.decode(payload, type=XferAck)
    assert ack.status == XferStatus.NACK_MISSING
    assert (ack.session_id, ack.request_id) == ("sess-2", 2)
    assert s._active_xfers == {}
    assert not cache.has_held_entries()


# ── ConsumerXfer.handle_ack ───────────────────────────────────────────────────


def test_consumer_xfer_handle_ack_ok_starts_read():
    data = _make_data()
    x = _xfer(data)
    assert x.handle_ack(_ok_ack(), agent_name="agent-1") is True
    assert x.transfer_handle == 99


def test_consumer_xfer_handle_ack_notif_msg_is_session_id_colon_mm_hash():
    data = _make_data()
    x = _xfer(data, consumer_session_id="my-sess", request_id=7)
    x.handle_ack(_ok_ack(mm_hash="h1", request_id=7), agent_name="agent-1")
    _, kwargs = data.post_read.call_args
    assert kwargs["notif_msg"] == b"my-sess:7:h1"


def test_consumer_xfer_handle_ack_forwards_correct_args():
    data = _make_data()
    x = _xfer(data)
    x.handle_ack(_ok_ack(src_indices=[5, 6]), agent_name="agent-1")
    args, _ = data.post_read.call_args
    assert args[0] == [10, 11]  # local block_indices
    assert args[1] == "agent-1"  # agent_name (not a raw handle)
    assert args[2] == [5, 6]  # remote src_block_indices


def test_consumer_xfer_handle_ack_resets_deadline():
    original = time.monotonic() + 2
    x = _xfer(deadline=original)
    x.handle_ack(_ok_ack(), agent_name="agent-1")
    assert x.deadline > original


def test_consumer_xfer_handle_ack_nack_returns_false():
    data = _make_data()
    x = _xfer(data)
    assert (
        x.handle_ack(XferAck(mm_hash="h1", status=XferStatus.NACK_MISSING), "a")
        is False
    )
    assert x.transfer_handle is None
    data.post_read.assert_not_called()


def test_consumer_xfer_handle_ack_block_count_mismatch_returns_false():
    """A shorter remote index list must fail the transfer, not raise."""
    data = _make_data()
    x = _xfer(data)
    assert x.handle_ack(_ok_ack(src_indices=[0]), agent_name="agent-1") is False
    assert x.transfer_handle is None
    data.post_read.assert_not_called()


def test_consumer_xfer_handle_ack_non_list_indices_returns_false():
    data = _make_data()
    x = _xfer(data)
    ack = _ok_ack(src_indices=[5, 6])
    ack.src_block_indices = "ab"  # type: ignore[assignment]
    assert x.handle_ack(ack, agent_name="agent-1") is False
    assert x.transfer_handle is None
    data.post_read.assert_not_called()


# ── ConsumerXfer.poll — WAITING_ACK ──────────────────────────────────────────


def test_consumer_xfer_poll_waiting_ack_before_deadline():
    assert _xfer().poll(time.monotonic()) == XferState.WAITING_ACK


def test_consumer_xfer_poll_waiting_ack_timeout():
    assert (
        _xfer(deadline=time.monotonic() - 1).poll(time.monotonic())
        == XferState.ACK_TIMEOUT
    )


# ── ConsumerXfer.poll — READING ───────────────────────────────────────────────


def test_consumer_xfer_poll_reading_proc():
    assert _started().poll(time.monotonic()) == XferState.READING


def test_consumer_xfer_poll_reading_done_releases_handle():
    data = _make_data(xfer_state="DONE")
    x = _started(data)
    assert x.poll(time.monotonic()) == XferState.DONE
    data.release_xfer_handle.assert_called_once_with(99)
    assert x.transfer_handle is None


def test_consumer_xfer_poll_reading_unexpected_state_fails():
    data = _make_data(xfer_state="ERR")
    x = _started(data)
    assert x.poll(time.monotonic()) == XferState.READ_FAILED
    data.release_xfer_handle.assert_called_once_with(99)


def test_consumer_xfer_poll_reading_exception_fails_gracefully():
    data = _make_data()
    data.check_xfer_state.side_effect = RuntimeError("nixl crash")
    x = _started(data)
    assert x.poll(time.monotonic()) == XferState.READ_FAILED


def test_consumer_xfer_poll_reading_exception_quarantines_if_in_flight():
    data = _make_data()
    data.check_xfer_state.side_effect = RuntimeError("nixl crash")
    data.xfer_in_flight.return_value = True
    x = _started(data)
    assert x.poll(time.monotonic()) == XferState.QUARANTINED
    data.release_xfer_handle.assert_called_once_with(99)
    assert x.transfer_handle is None
    assert x.poll(time.monotonic()) == XferState.QUARANTINED
    data.xfer_in_flight.return_value = False
    assert x.poll(time.monotonic()) == XferState.SETTLED


def test_consumer_xfer_poll_timeout_quarantines_without_releasing():
    data = _make_data(xfer_state="PROC")
    x = _started(data)
    assert x.poll(time.monotonic() + 9999) == XferState.QUARANTINED
    data.release_xfer_handle.assert_not_called()
    assert x.transfer_handle == 99


# ── ConsumerXfer.poll — QUARANTINED ───────────────────────────────────────────


def test_consumer_xfer_quarantined_proc_stays():
    data = _make_data(xfer_state="PROC")
    x = _started(data)
    x.poll(time.monotonic() + 9999)  # → QUARANTINED
    assert x.poll(time.monotonic()) == XferState.QUARANTINED
    data.release_xfer_handle.assert_not_called()


def test_consumer_xfer_quarantined_terminal_settles():
    data = _make_data(xfer_state="PROC")
    x = _started(data)
    x.poll(time.monotonic() + 9999)  # → QUARANTINED
    data.check_xfer_state.return_value = "DONE"
    assert x.poll(time.monotonic()) == XferState.SETTLED
    data.release_xfer_handle.assert_called_once_with(99)
    assert x.transfer_handle is None


def test_consumer_xfer_quarantined_exception_settles():
    data = _make_data(xfer_state="PROC")
    x = _started(data)
    x.poll(time.monotonic() + 9999)
    data.check_xfer_state.side_effect = RuntimeError("gone")
    assert x.poll(time.monotonic()) == XferState.SETTLED


def test_consumer_xfer_quarantined_timeout_evicts_blocks():
    """Quarantine timeout should release handle and return READ_FAILED."""
    data = _make_data(xfer_state="PROC")
    x = _started(data)
    # First poll transitions to QUARANTINED (deadline extended by 60s)
    x.poll(time.monotonic() + 9999)
    # Second poll with expired quarantine deadline should evict
    expired_time = time.monotonic() + 9999 + _CONSUMER_QUARANTINE_TIMEOUT_S + 1
    assert x.poll(expired_time) == XferState.READ_FAILED
    data.release_xfer_handle.assert_called_once_with(99)
    assert x.transfer_handle is None


def test_consumer_xfer_quarantine_timeout_keeps_blocks_while_transfer_runs():
    """A release that cannot end the transfer must not free its blocks."""
    data = _make_data(xfer_state="PROC")
    data.xfer_in_flight.return_value = True
    x = _started(data)
    x.poll(time.monotonic() + 9999)  # → QUARANTINED
    expired_time = time.monotonic() + 9999 + _CONSUMER_QUARANTINE_TIMEOUT_S + 1
    assert x.poll(expired_time) == XferState.QUARANTINED
    data.release_xfer_handle.assert_called_once_with(99)
    assert x.poll(expired_time + 1) == XferState.QUARANTINED
    data.xfer_in_flight.return_value = False
    assert x.poll(expired_time + 2) == XferState.SETTLED
    data.xfer_in_flight.assert_called_with(99)
    data.release_xfer_handle.assert_called_once()


# ── ConsumerXfer.cancel / release ────────────────────────────────────────────


def test_consumer_xfer_cancel_valid_in_waiting_ack():
    _xfer().cancel()  # must not raise


def test_consumer_xfer_cancel_raises_when_read_started():
    with pytest.raises(AssertionError):
        _started().cancel()


def test_consumer_xfer_release_releases_handle():
    data = _make_data()
    x = _started(data)
    x.release()
    data.release_xfer_handle.assert_called_once_with(99)


def test_consumer_xfer_release_noop_when_no_handle():
    data = _make_data()
    _xfer(data).release()
    data.release_xfer_handle.assert_not_called()


# ── ConsumerSession ───────────────────────────────────────────────────────────


def _make_consumer_session(data=None):
    zmq_conn = MagicMock()
    zmq_conn.recv.return_value = []
    return ConsumerSession(
        addr=("host", 1234),
        zmq_conn=zmq_conn,
        transport=MagicMock(),
        data=data or _make_data(),
        compat_hash="hash-abc",
    )


def test_consumer_session_has_stable_session_id():
    s = _make_consumer_session()
    assert isinstance(s._session_id, str) and len(s._session_id) > 0
    assert s._session_id == s._session_id  # stable


def test_consumer_session_start_xfer_sends_req_with_session_id():
    import msgspec

    s = _make_consumer_session()
    s.start_xfer("h1", [0, 1], deadline=time.monotonic() + 10)
    raw = s._zmq.send.call_args[0][0]
    req = msgspec.msgpack.decode(raw, type=XferReq)
    assert req.mm_hash == "h1"
    assert req.session_id == s._session_id


def test_consumer_session_poll_done_goes_to_completed():
    import msgspec

    data = _make_data(xfer_state="PROC")
    s = _make_consumer_session(data)
    s.start_xfer("h1", [0, 1], deadline=time.monotonic() + 10)

    ack = XferAck(
        mm_hash="h1",
        status=XferStatus.OK,
        session_id=s._session_id,
        request_id=1,
        src_block_indices=[5, 6],
        agent_metadata=b"meta",
        mem_descriptor=b"desc",
    )
    data.add_remote_peer.return_value = "agent-1"
    raw_ack = msgspec.msgpack.encode(ack)

    data.check_xfer_state.return_value = "DONE"
    s.poll([raw_ack], time.monotonic())

    results = s.take_results()
    assert "h1" in results.completed
    assert not results.tombstoned


def test_consumer_session_poll_nack_goes_to_tombstoned():
    import msgspec

    s = _make_consumer_session()
    s.start_xfer("h1", [0, 1], deadline=time.monotonic() + 10)
    nack = XferAck(
        mm_hash="h1",
        status=XferStatus.NACK_MISSING,
        session_id=s._session_id,
        request_id=1,
    )
    s.poll([msgspec.msgpack.encode(nack)], time.monotonic())
    results = s.take_results()
    assert "h1" in results.tombstoned
    assert not results.completed


@pytest.mark.parametrize("indices", [[0], [0, 1, 2]])
def test_consumer_session_poll_block_count_mismatch_tombstones(indices):
    """Reject the mismatched transfer before changing the peer registration."""
    data = _make_data()
    s = _make_consumer_session(data)
    s.start_xfer("h1", [0, 1], deadline=time.monotonic() + 10)
    ack = _ok_ack(session_id=s._session_id, src_indices=indices)
    s.poll([msgspec.msgpack.encode(ack)], time.monotonic())
    results = s.take_results()
    assert "h1" in results.tombstoned
    assert not results.completed
    data.add_remote_peer.assert_not_called()
    data.post_read.assert_not_called()


def test_consumer_session_poll_not_ready_nack_goes_to_retryable():
    """A not-ready NACK must not tombstone: tombstoning admits the request with
    no embedding, which is fatal once the media has been rewritten away."""
    import msgspec

    s = _make_consumer_session()
    s.start_xfer("h1", [0, 1], deadline=time.monotonic() + 10)
    nack = XferAck(
        mm_hash="h1",
        status=XferStatus.NACK_NOT_READY,
        session_id=s._session_id,
        request_id=1,
    )
    s.poll([msgspec.msgpack.encode(nack)], time.monotonic())
    results = s.take_results()
    assert "h1" in results.retryable
    assert not results.tombstoned
    assert not results.completed


def test_consumer_session_ack_timeout_reports_retry_once():
    """A delayed producer ACK is retryable, and its result is drained once."""
    s = _make_consumer_session()
    s.start_xfer("h1", [0, 1], deadline=time.monotonic() - 1)
    s.poll([], time.monotonic())
    r1 = s.take_results()
    assert "h1" in r1.retryable
    assert not r1.tombstoned
    r2 = s.take_results()
    assert not r2.retryable  # cleared after first take


def test_consumer_session_on_peer_down_cancels_waiting_ack():
    s = _make_consumer_session()
    s.start_xfer("h1", [0, 1], deadline=time.monotonic() + 60)
    s.on_peer_down()
    results = s.take_results()
    assert "h1" in results.retryable
    assert not results.tombstoned


def test_consumer_session_peer_down_read_settles_once_done():
    """A READ in flight when its producer goes down must still settle."""
    import msgspec

    data = _make_data(xfer_state="PROC")
    data.add_remote_peer.return_value = "agent-1"
    s = _make_consumer_session(data)
    s.start_xfer("h1", [0, 1], deadline=time.monotonic() + 10)
    s.poll(
        [msgspec.msgpack.encode(_ok_ack(session_id=s._session_id))], time.monotonic()
    )
    s.on_peer_down()
    assert "h1" in s.take_results().quarantined

    (xfer,) = s.take_quarantined()
    assert s.take_quarantined() == []
    assert xfer.poll(time.monotonic()) == XferState.QUARANTINED
    data.check_xfer_state.return_value = "DONE"
    assert xfer.poll(time.monotonic()) == XferState.SETTLED
    data.release_xfer_handle.assert_called_once_with(99)


def test_consumer_session_late_ack_past_deadline_does_not_post_read():
    """An OK XferAck arriving at or after the consumer's ACK deadline must not
    start a READ against blocks whose producer pin lease may have expired."""
    import msgspec

    data = _make_data(xfer_state="DONE")
    data.add_remote_peer.return_value = "agent-1"
    s = _make_consumer_session(data)

    now = time.monotonic()
    s.start_xfer("h1", [0, 1], deadline=now - 1.0)
    raw_ack = msgspec.msgpack.encode(
        _ok_ack(mm_hash="h1", session_id=s._session_id, request_id=1)
    )

    s.poll([raw_ack], now)

    data.post_read.assert_not_called()
    results = s.take_results()
    assert "h1" in results.retryable
    assert not results.completed
    assert not results.tombstoned
    assert not s.has_in_flight()


def test_consumer_session_ack_at_exact_deadline_is_expired():
    """At now == deadline, both ConsumerXfer.poll() and _dispatch_ack() treat
    the attempt as expired."""
    import msgspec

    data = _make_data(xfer_state="DONE")
    data.add_remote_peer.return_value = "agent-1"
    s = _make_consumer_session(data)

    now = time.monotonic()
    s.start_xfer("h1", [0, 1], deadline=now)
    raw_ack = msgspec.msgpack.encode(
        _ok_ack(mm_hash="h1", session_id=s._session_id, request_id=1)
    )

    s.poll([raw_ack], now)

    data.post_read.assert_not_called()
    results = s.take_results()
    assert "h1" in results.retryable
    assert not results.completed
    assert not results.tombstoned


def test_consumer_session_late_nack_at_or_past_deadline_does_not_tombstone():
    """A late terminal NACK arriving once the attempt already expired must not
    tombstone; the expired attempt transitions to retryable ACK_TIMEOUT."""
    import msgspec

    data = _make_data()
    s = _make_consumer_session(data)

    now = time.monotonic()
    s.start_xfer("h1", [0, 1], deadline=now - 1.0)
    raw_nack = msgspec.msgpack.encode(
        XferAck(
            mm_hash="h1",
            status=XferStatus.NACK_MISSING,
            session_id=s._session_id,
            request_id=1,
        )
    )

    s.poll([raw_nack], now)

    data.post_read.assert_not_called()
    results = s.take_results()
    assert "h1" in results.retryable
    assert not results.tombstoned
    assert not results.completed


def test_consumer_session_stale_ack_from_timed_out_attempt_ignored_on_retry():
    """After Attempt #1 times out and Attempt #2 is sent with a fresh deadline,
    a delayed OK ACK or NACK from Attempt #1 must not start a READ or tombstone
    Attempt #2."""
    import msgspec

    data = _make_data(xfer_state="DONE")
    data.add_remote_peer.return_value = "agent-1"
    s = _make_consumer_session(data)

    now = time.monotonic()
    # Attempt #1 (request_id=1) times out.
    s.start_xfer("h1", [0, 1], deadline=now - 1.0)
    s.poll([], now)
    assert "h1" in s.take_results().retryable

    # Attempt #2 (request_id=2) starts with a fresh deadline.
    s.start_xfer("h1", [2, 3], deadline=now + 10.0)
    stale_ok = msgspec.msgpack.encode(
        _ok_ack(mm_hash="h1", session_id=s._session_id, request_id=1)
    )
    stale_nack = msgspec.msgpack.encode(
        XferAck(
            mm_hash="h1",
            status=XferStatus.NACK_MISSING,
            session_id=s._session_id,
            request_id=1,
        )
    )

    # Neither stale OK nor stale NACK from Attempt #1 may affect Attempt #2.
    s.poll([stale_ok, stale_nack], now)
    data.post_read.assert_not_called()
    r = s.take_results()
    assert not r.completed
    assert not r.tombstoned
    assert not r.retryable
    assert s.has_in_flight()

    # Attempt #2's own ACK succeeds and carries request_id=2 in notif_msg.
    fresh_ok = msgspec.msgpack.encode(
        _ok_ack(mm_hash="h1", session_id=s._session_id, request_id=2)
    )
    s.poll([fresh_ok], now)
    data.post_read.assert_called_once()
    assert data.post_read.call_args.kwargs["notif_msg"] == (
        f"{s._session_id}:2:h1".encode()
    )
    assert "h1" in s.take_results().completed


def test_consumer_session_ack_past_producer_pin_lease_does_not_post_read(monkeypatch):
    """Even when consumer_ack_timeout_s > PRODUCER_PIN_LEASE_S, an OK ACK
    arriving at/after t_send + PRODUCER_PIN_LEASE_S must not start a READ."""
    import msgspec

    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    data = _make_data(xfer_state="DONE")
    data.add_remote_peer.return_value = "agent-1"
    s = _make_consumer_session(data)

    # Consumer configured with a 60s ACK timeout (> 30s producer pin lease).
    s.start_xfer("h1", [0, 1], deadline=clock[0] + 60.0)

    # ACK arrives at t_send + PRODUCER_PIN_LEASE_S + 1s (still < 60s deadline).
    clock[0] += PRODUCER_PIN_LEASE_S + 1.0
    raw_ack = msgspec.msgpack.encode(
        _ok_ack(mm_hash="h1", session_id=s._session_id, request_id=1)
    )
    s.poll([raw_ack], clock[0])

    data.post_read.assert_not_called()
    results = s.take_results()
    assert "h1" in results.retryable
    assert not results.completed
    assert not s.has_in_flight()


def test_consumer_xfer_read_done_after_producer_lease_deadline_is_discarded(
    monkeypatch,
):
    """A READ whose completion is observed at or after the earliest producer
    pin lease expiry must not be promoted."""
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    data = _make_data(xfer_state="PROC")
    x = _xfer(
        data,
        deadline=clock[0] + PRODUCER_PIN_LEASE_S,
        lease_deadline=clock[0] + PRODUCER_PIN_LEASE_S,
    )
    # ACK arrives 25s after send -> read deadline must clamp to lease_deadline (1030).
    clock[0] = 1025.0
    assert x.handle_ack(_ok_ack(), agent_name="agent-1", now=clock[0]) is True
    assert x.deadline == 1000.0 + PRODUCER_PIN_LEASE_S

    # Even if NIXL reports DONE at t=1030.5 (>= lease_deadline), discard it.
    data.check_xfer_state.return_value = "DONE"
    assert x.poll(1000.0 + PRODUCER_PIN_LEASE_S + 0.5) == XferState.READ_FAILED
    data.release_xfer_handle.assert_called_once_with(99)


def test_consumer_xfer_quarantined_exception_stays_quarantined_if_in_flight():
    """If check_xfer_state raises during quarantine and the transport still
    reports the handle in flight, blocks must stay quarantined."""
    data = _make_data(xfer_state="PROC")
    data.xfer_in_flight.return_value = True
    x = _started(data)
    x.poll(time.monotonic() + 9999)  # -> QUARANTINED
    data.check_xfer_state.side_effect = RuntimeError("transient query error")

    assert x.poll(time.monotonic()) == XferState.QUARANTINED
    data.release_xfer_handle.assert_called_once_with(99)
    assert x.transfer_handle is None

    data.xfer_in_flight.return_value = False
    assert x.poll(time.monotonic()) == XferState.SETTLED


def test_consumer_session_rechecks_lease_after_peer_registration(monkeypatch):
    """If peer registration stalls past the producer's pin lease, _dispatch_ack
    must not post a READ using the stale pre-poll timestamp."""
    import msgspec

    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    data = _make_data(xfer_state="DONE")

    def slow_register(_meta, _desc):
        clock[0] = 1000.0 + PRODUCER_PIN_LEASE_S
        return "agent-1"

    data.add_remote_peer.side_effect = slow_register
    s = _make_consumer_session(data)
    s.start_xfer("h1", [0, 1], deadline=clock[0] + PRODUCER_PIN_LEASE_S)

    poll_ts = clock[0] + PRODUCER_PIN_LEASE_S - 0.5
    clock[0] = poll_ts
    raw_ack = msgspec.msgpack.encode(
        _ok_ack(mm_hash="h1", session_id=s._session_id, request_id=1)
    )
    s.poll([raw_ack], poll_ts)

    data.post_read.assert_not_called()
    results = s.take_results()
    assert "h1" in results.retryable
    assert not results.completed


def test_consumer_xfer_rechecks_lease_after_observing_done(monkeypatch):
    """If check_xfer_state() returns DONE after the monotonic clock has crossed
    lease_deadline, the completion must be discarded rather than promoted."""
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    data = _make_data(xfer_state="PROC")

    def slow_check(_handle):
        clock[0] = 1000.0 + PRODUCER_PIN_LEASE_S
        return "DONE"

    data.check_xfer_state.side_effect = slow_check
    x = _xfer(
        data,
        deadline=clock[0] + PRODUCER_PIN_LEASE_S,
        lease_deadline=clock[0] + PRODUCER_PIN_LEASE_S,
    )
    assert x.handle_ack(_ok_ack(), agent_name="agent-1", now=clock[0]) is True

    poll_ts = 1000.0 + PRODUCER_PIN_LEASE_S - 0.1
    clock[0] = poll_ts
    assert x.poll(poll_ts) == XferState.READ_FAILED
    data.release_xfer_handle.assert_called_once_with(99)


def test_consumer_session_accepts_legacy_nack_without_request_id(caplog):
    """During a rolling upgrade against a pre-v4 producer, NACK replies omit
    session_id and request_id (decoding as '' and 0). ConsumerSession must
    still act on them (logging NACK_VERSION at WARNING and tombstoning) while
    continuing to drop uncorrelatable OK replies and wrong-session NACKs."""
    import logging

    import msgspec

    data = _make_data(xfer_state="DONE")
    data.add_remote_peer.return_value = "agent-1"
    s = _make_consumer_session(data)
    now = time.monotonic()

    # Uncorrelatable OK (request_id=0, session_id="") must still be ignored.
    s.start_xfer("h1", [0, 1], deadline=now + 10.0)
    legacy_ok = msgspec.msgpack.encode(
        XferAck(
            mm_hash="h1",
            status=XferStatus.OK,
            src_block_indices=[5, 6],
            agent_metadata=b"meta",
            mem_descriptor=b"desc",
        )
    )
    wrong_session_nack = msgspec.msgpack.encode(
        XferAck(
            mm_hash="h1",
            status=XferStatus.NACK_VERSION,
            session_id="other-session",
            request_id=0,
        )
    )
    s.poll([legacy_ok, wrong_session_nack], now)
    data.post_read.assert_not_called()
    r = s.take_results()
    assert not r.completed and not r.tombstoned and not r.retryable
    assert s.has_in_flight()

    # Pre-v4 NACK_VERSION (request_id=0, session_id="") tombstones immediately
    # and logs at WARNING.
    legacy_version_nack = msgspec.msgpack.encode(
        XferAck(mm_hash="h1", status=XferStatus.NACK_VERSION)
    )
    with caplog.at_level(logging.WARNING):
        s.poll([legacy_version_nack], now)
    r = s.take_results()
    assert "h1" in r.tombstoned
    assert not r.retryable
    assert not s.has_in_flight()
    assert any(
        rec.levelno >= logging.WARNING and "NACK_VERSION" in rec.getMessage()
        for rec in caplog.records
    )

    # Pre-v4 NACK_NOT_READY remains retryable.
    s.start_xfer("h2", [2, 3], deadline=now + 10.0)
    legacy_not_ready = msgspec.msgpack.encode(
        XferAck(mm_hash="h2", status=XferStatus.NACK_NOT_READY)
    )
    s.poll([legacy_not_ready], now)
    r = s.take_results()
    assert "h2" in r.retryable
    assert not r.tombstoned


def test_consumer_session_batch_ack_deadline_expires_during_dispatch(monkeypatch):
    """If handling an earlier ACK in a poll() batch advances the monotonic
    clock past a later reply's ACK deadline (even while its pin lease is still
    valid), the later OK must not post a READ and must transition to retryable
    in the same poll() call."""
    import msgspec

    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    data = _make_data(xfer_state="DONE")
    data.add_remote_peer.return_value = "agent-1"
    posted: list[bytes] = []

    def slow_post_read(
        local_idx, agent, remote_idx, *, notif_msg, deadline=None, peer_addr=None
    ):
        posted.append(notif_msg)
        # Processing h1 stalls past h2's ACK deadline (1005.0), while h2's
        # producer pin lease (1030.0) is still well in the future.
        clock[0] = 1005.5
        return 99

    data.post_read.side_effect = slow_post_read
    s = _make_consumer_session(data)

    # Both attempts have a 5s ACK deadline (< 30s PRODUCER_PIN_LEASE_S).
    s.start_xfer("h1", [0, 1], deadline=clock[0] + 5.0)
    s.start_xfer("h2", [2, 3], deadline=clock[0] + 5.0)

    poll_ts = 1004.5
    clock[0] = poll_ts
    ack1 = msgspec.msgpack.encode(
        _ok_ack(mm_hash="h1", session_id=s._session_id, request_id=1)
    )
    ack2 = msgspec.msgpack.encode(
        _ok_ack(mm_hash="h2", session_id=s._session_id, request_id=2)
    )

    s.poll([ack1, ack2], poll_ts)

    assert len(posted) == 1
    assert posted[0] == f"{s._session_id}:1:h1".encode()
    results = s.take_results()
    assert "h1" in results.completed
    assert "h2" in results.retryable
    assert "h2" not in results.completed
    assert "h2" not in results.tombstoned
    assert not s.has_in_flight()


def test_consumer_session_rechecks_ack_deadline_after_peer_registration(monkeypatch):
    """If peer registration stalls past an attempt's ACK deadline while the
    producer pin lease is still valid, _dispatch_ack must not post a READ."""
    import msgspec

    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    data = _make_data(xfer_state="DONE")

    def slow_register(_meta, _desc):
        clock[0] = 1005.5  # past 5s ACK deadline, before 30s pin lease
        return "agent-1"

    data.add_remote_peer.side_effect = slow_register
    s = _make_consumer_session(data)
    s.start_xfer("h1", [0, 1], deadline=clock[0] + 5.0)

    poll_ts = 1004.5
    clock[0] = poll_ts
    raw_ack = msgspec.msgpack.encode(
        _ok_ack(mm_hash="h1", session_id=s._session_id, request_id=1)
    )
    s.poll([raw_ack], poll_ts)

    data.post_read.assert_not_called()
    results = s.take_results()
    assert "h1" in results.retryable
    assert not results.completed
    assert not s.has_in_flight()


def test_consumer_session_v4_to_v3_rolling_upgrade_handshake(caplog):
    """End-to-end wire check: a v4 ConsumerSession.start_xfer() payload must
    cause a v3 decoder (default connector_version=3) to emit NACK_VERSION
    without session_id/request_id, and the v4 consumer must tombstone and log
    at WARNING immediately."""
    import logging

    import msgspec

    class _V3XferReq(msgspec.Struct, tag="req", omit_defaults=True):
        mm_hash: str
        compatibility_hash: str
        session_id: str = ""
        connector_version: int = 3

    class _V3XferAck(msgspec.Struct, tag="ack", omit_defaults=True):
        mm_hash: str
        status: XferStatus

    data = _make_data(xfer_state="DONE")
    s = _make_consumer_session(data)
    now = time.monotonic()
    s.start_xfer("h1", [0, 1], deadline=now + 10.0)

    # Decode the exact wire bytes sent by start_xfer() with a pre-v4 schema.
    raw_req = s._zmq.send.call_args[0][0]
    v3_req = msgspec.msgpack.decode(raw_req, type=_V3XferReq)
    assert v3_req.connector_version != 3

    v3_nack = msgspec.msgpack.encode(
        _V3XferAck(mm_hash=v3_req.mm_hash, status=XferStatus.NACK_VERSION)
    )
    with caplog.at_level(logging.WARNING):
        s.poll([v3_nack], now)

    results = s.take_results()
    assert "h1" in results.tombstoned
    assert not results.retryable
    assert not results.completed
    data.post_read.assert_not_called()
    assert any(
        rec.levelno >= logging.WARNING and "NACK_VERSION" in rec.getMessage()
        for rec in caplog.records
    )


def test_consumer_session_quarantines_partial_read():
    """A partial READ must quarantine blocks until the handle settles."""
    import msgspec

    from vllm.distributed.ec_transfer.ec_connector.cpu.data.base import (
        PartialTransferError,
    )

    data = _make_data(xfer_state="PROC")
    s = _make_consumer_session(data)
    now = time.monotonic()

    data.add_remote_peer.return_value = "agent-1"
    data.post_read.side_effect = PartialTransferError("partial", handle=555)
    data.xfer_in_flight.return_value = True

    s.start_xfer("h2", [2, 3], deadline=now + 10.0)
    raw_ack2 = msgspec.msgpack.encode(
        _ok_ack(mm_hash="h2", session_id=s._session_id, request_id=1)
    )
    s.poll([raw_ack2], now)
    r = s.take_results()
    assert "h2" in r.quarantined
    assert "h2" not in r.tombstoned
    assert not r.settled
    assert s.has_in_flight()

    # Once the partial handle settles, the quarantined xfer clears its blocks.
    data.xfer_in_flight.return_value = False
    s.poll([], now + 1.0)
    r = s.take_results()
    assert r.settled == [("h2", [2, 3])]
    assert not s.has_in_flight()
