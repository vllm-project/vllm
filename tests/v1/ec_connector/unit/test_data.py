# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DataTransport ABC, NixlDataTransport and MoRIIODataTransport."""

import gc
import os
import time
import uuid
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.moriio as moriio_mod
from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.base import (
    DataTransport,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.moriio import (
    MoRIIODataTransport,
    _merge_segments,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.protocol import (
    XferAck,
    XferStatus,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.session import (
    ConsumerXfer,
    XferState,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.utils import (
    deserialize_mem_descriptor,
    serialize_region_layout,
)

_NIXL_PATH = "vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.nixl"


# ── helpers ───────────────────────────────────────────────────────────────────


def _make_nixl_mock(prep_side_effect=None) -> MagicMock:
    nixl = MagicMock()
    nixl.get_agent_metadata.return_value = b"agent-meta"
    nixl.get_reg_descs.return_value = MagicMock()
    nixl.get_xfer_descs.return_value = MagicMock()
    nixl.prep_xfer_dlist.side_effect = prep_side_effect or [77, 88]
    nixl.add_remote_agent.return_value = "remote-agent-1"
    nixl.get_new_notifs.return_value = {}
    nixl.check_xfer_state.return_value = "PROC"
    return nixl


def _make_transport(nixl_mock=None, base_ptr=0, num_blocks=4, block_size=64):
    from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.nixl import (
        NixlDataTransport,
    )

    mock = nixl_mock or _make_nixl_mock()
    with (
        patch(f"{_NIXL_PATH}.NixlWrapper", return_value=mock),
        patch(f"{_NIXL_PATH}.nixl_agent_config", return_value=MagicMock()),
    ):
        t = NixlDataTransport(
            "agent", base_ptr, num_blocks, block_size, num_blocks * block_size
        )
    t._nixl = mock
    return t


def _make_recording_nixl_mock() -> MagicMock:
    """A NIXL mock whose prepped dlists are the descriptor lists behind them."""

    def _rows(descs):
        # descs may be the Nx3 array form or a tuple list; rows make both
        # comparable with ==
        return [tuple(r) for r in descs]

    nixl = _make_nixl_mock()
    nixl.get_xfer_descs.side_effect = lambda descs, mem_type: _rows(descs)
    nixl.prep_xfer_dlist.side_effect = lambda agent, descs: (agent, descs)
    return nixl


# ── ABC ───────────────────────────────────────────────────────────────────────


def test_data_transport_abc_cannot_be_instantiated():
    with pytest.raises(TypeError):
        DataTransport()  # type: ignore[abstract]


# ── NixlDataTransport construction ───────────────────────────────────────────


def test_nixl_data_transport_registers_memory_on_init():
    nixl = _make_nixl_mock()
    _make_transport(nixl)
    nixl.register_memory.assert_called_once()


def test_nixl_data_transport_unwinds_registration_if_init_fails():
    """A failure after register_memory must not leave the region pinned.

    __init__ propagates, so the caller never gets a transport to deregister.
    """
    nixl = _make_nixl_mock(prep_side_effect=RuntimeError("no dlist"))
    from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.nixl import (
        NixlDataTransport,
    )

    with (
        patch(f"{_NIXL_PATH}.NixlWrapper", return_value=nixl),
        patch(f"{_NIXL_PATH}.nixl_agent_config", return_value=MagicMock()),
        pytest.raises(RuntimeError, match="no dlist"),
    ):
        NixlDataTransport("agent", 0, 4, 64, 256)

    nixl.deregister_memory.assert_called_once_with(nixl.get_reg_descs.return_value)


def test_nixl_data_transport_raises_if_nixl_unavailable():
    from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.nixl import (
        NixlDataTransport,
    )

    with (
        patch(f"{_NIXL_PATH}.NixlWrapper", None),
        patch(f"{_NIXL_PATH}.nixl_agent_config", None),
        pytest.raises(RuntimeError, match="requires NIXL"),
    ):
        NixlDataTransport("a", 0, 1, 64, 64)


# ── public accessors ──────────────────────────────────────────────────────────


def test_get_agent_metadata_returns_nixl_blob():
    assert _make_transport().get_agent_metadata() == b"agent-meta"


def test_get_mem_descriptor_roundtrips_block_descs():
    t = _make_transport()
    raw = t.get_mem_descriptor()
    assert isinstance(raw, bytes) and len(raw) > 0


@pytest.mark.parametrize(
    "base_ptr,num_blocks,block_size",
    [(0x7F00_0000_0000, 5, 4096), (4096, 3, 64)],
)
def test_peer_preps_the_same_dlist_the_producer_registered(
    base_ptr, num_blocks, block_size
):
    """A peer rebuilds the producer's per-block dlist from get_mem_descriptor alone.

    Breaks if the producer's local dlist stops being what the layout describes
    (blocks that are not contiguous or not equal in size, a different device id),
    or if the layout's fields are encoded and decoded in different orders.
    """
    producer_nixl = _make_recording_nixl_mock()
    consumer_nixl = _make_recording_nixl_mock()
    producer = _make_transport(producer_nixl, base_ptr, num_blocks, block_size)
    consumer = _make_transport(consumer_nixl)

    agent = consumer.add_remote_peer(
        producer.get_agent_metadata(), producer.get_mem_descriptor()
    )

    _, producer_dlist = producer._local_xfer_handle
    (_, consumer_dlist), descriptor_count = consumer._peer_handles[agent]
    assert consumer_dlist == producer_dlist
    assert len(consumer_dlist) == descriptor_count == num_blocks


def test_nixl_mem_descriptor_size_does_not_grow_with_the_region():
    """The descriptor travels with every grant, so it must not scale with blocks."""
    small = _make_transport(num_blocks=1, block_size=4096)
    large = _make_transport(num_blocks=100_000, block_size=4096)
    assert len(large.get_mem_descriptor()) <= len(small.get_mem_descriptor()) + 4


def test_nixl_transport_builds_dlists_from_the_array_form():
    """Both dlists must come from the vectorized Nx3 form, not the per-block
    tuple list, which stalls the scheduler thread at large EC regions."""
    import numpy as np

    nixl = _make_nixl_mock()
    t = _make_transport(nixl, num_blocks=7, block_size=4096)
    local_descs = nixl.get_xfer_descs.call_args[0][0]
    assert isinstance(local_descs, np.ndarray)
    assert local_descs.shape == (7, 3)

    t.add_remote_peer(b"meta", serialize_region_layout((0x7F00, 5, 4096, 0)))
    remote_descs = nixl.get_xfer_descs.call_args[0][0]
    assert isinstance(remote_descs, np.ndarray)
    assert remote_descs.shape == (5, 3)


# ── add_remote_peer ───────────────────────────────────────────────────────────


def test_add_remote_peer_returns_agent_name_and_stores_handle_internally():
    nixl = _make_nixl_mock(prep_side_effect=[77, 88])
    t = _make_transport(nixl)
    mem_desc = serialize_region_layout((0, 1, 64, 0))
    agent_name = t.add_remote_peer(b"meta", mem_desc)
    assert agent_name == "remote-agent-1"
    # Dlist handle stored internally; accessible via _peer_handles.
    assert t._peer_handles["remote-agent-1"] == (88, 1)


def test_add_remote_peer_registers_remote_agent():
    nixl = _make_nixl_mock(prep_side_effect=[77, 88])
    t = _make_transport(nixl)
    mem_desc = serialize_region_layout((0, 1, 64, 0))
    t.add_remote_peer(b"fresh-meta", mem_desc)
    nixl.add_remote_agent.assert_called_once_with(b"fresh-meta")


# ── remove_remote_peer ────────────────────────────────────────────────────────


def test_remove_remote_peer_delegates_to_nixl():
    t = _make_transport()
    t.remove_remote_peer("agent-x")
    t._nixl.remove_remote_agent.assert_called_once_with("agent-x")


def test_remove_remote_peer_swallows_exceptions():
    t = _make_transport()
    t._nixl.remove_remote_agent.side_effect = RuntimeError("gone")
    t.remove_remote_peer("agent-x")  # must not raise


def test_remove_remote_peer_defers_until_active_reads_settle():
    """remove_remote_peer() must not remove remote NIXL metadata while READs to
    that peer remain unsettled (NIXL 1.5.2 fails check_xfer_state with
    NOT_FOUND once the remote agent is removed)."""
    nixl = _make_nixl_mock(prep_side_effect=[77, 88, 99])
    removed_agents: set[str] = set()
    handle_states: dict[int, str] = {101: "PROC", 102: "PROC"}
    nixl.make_prepped_xfer.side_effect = [101, 102]

    def check_state(handle):
        if "remote-agent-1" in removed_agents:
            raise RuntimeError("NIXL_ERR_NOT_FOUND")
        return handle_states[handle]

    def remove_agent(name):
        removed_agents.add(name)

    nixl.check_xfer_state.side_effect = check_state
    nixl.remove_remote_agent.side_effect = remove_agent

    t = _make_transport(nixl)
    mem_desc = serialize_region_layout((0, 4, 64, 0))
    agent = t.add_remote_peer(b"meta", mem_desc)
    h1 = t.post_read([0], agent, [0], notif_msg=b"s:1:a")
    h2 = t.post_read([1], agent, [1], notif_msg=b"s:2:b")

    # Peer goes down while both READs are still in progress.
    t.remove_remote_peer(agent)
    assert agent not in removed_agents
    nixl.remove_remote_agent.assert_not_called()

    # Settling h1 leaves h2 active, so remote metadata must stay registered.
    handle_states[h1] = "DONE"
    t.release_xfer_handle(h1)
    assert agent not in removed_agents
    nixl.remove_remote_agent.assert_not_called()

    # Attempting to release h2 while PROC parks it without removing the peer.
    t.release_xfer_handle(h2)
    assert t.xfer_in_flight(h2)
    assert agent not in removed_agents
    nixl.remove_remote_agent.assert_not_called()

    # Once h2 finishes and unparks, deferred remove_remote_agent finally runs.
    handle_states[h2] = "DONE"
    assert not t.xfer_in_flight(h2)
    assert agent in removed_agents
    nixl.remove_remote_agent.assert_called_once_with(agent)


def test_re_adding_peer_cancels_deferred_removal():
    """If a peer re-registers under the same agent_name before an old handle
    settles, settling that old handle must not remove the live peer."""
    nixl = _make_nixl_mock(prep_side_effect=[77, 88, 99])
    nixl.make_prepped_xfer.return_value = 101
    nixl.check_xfer_state.return_value = "PROC"
    t = _make_transport(nixl)
    mem_desc = serialize_region_layout((0, 4, 64, 0))

    agent = t.add_remote_peer(b"meta-1", mem_desc)
    h1 = t.post_read([0], agent, [0], notif_msg=b"s:1:a")
    t.remove_remote_peer(agent)
    nixl.remove_remote_agent.assert_not_called()

    # Same agent_name re-registers before h1 finishes.
    assert t.add_remote_peer(b"meta-2", mem_desc) == agent
    nixl.check_xfer_state.return_value = "DONE"
    t.release_xfer_handle(h1)
    nixl.remove_remote_agent.assert_not_called()


def test_nixl_agent_names_are_unique_when_engine_id_is_reused():
    from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.nixl import (
        NixlDataTransport,
    )

    with (
        patch(
            f"{_NIXL_PATH}.NixlWrapper",
            side_effect=[_make_nixl_mock(), _make_nixl_mock()],
        ) as wrapper,
        patch(f"{_NIXL_PATH}.nixl_agent_config"),
    ):
        NixlDataTransport("engine", 0, 4, 64, 256)
        NixlDataTransport("engine", 0, 4, 64, 256)

    first, second = (call.args[0] for call in wrapper.call_args_list)
    assert first != second


def test_peer_registration_failures_preserve_deferred_removal():
    """An unrelated registration error must propagate while a READ drains."""
    nixl = _make_nixl_mock(prep_side_effect=[77, 88, RuntimeError("bad dlist"), 99])
    nixl.make_prepped_xfer.return_value = 101
    nixl.check_xfer_state.return_value = "PROC"
    t = _make_transport(nixl)
    mem_desc = serialize_region_layout((0, 4, 64, 0))

    agent = t.add_remote_peer(b"meta-1", mem_desc)
    h1 = t.post_read([0], agent, [0], notif_msg=b"s:1:a")
    t.remove_remote_peer(agent)
    nixl.remove_remote_agent.assert_not_called()

    nixl.add_remote_agent.side_effect = ValueError("invalid metadata for peer B")
    with pytest.raises(ValueError, match="invalid metadata for peer B"):
        t.add_remote_peer(b"peer-b-meta", mem_desc)
    nixl.remove_remote_agent.assert_not_called()

    # If dlist preparation fails, the old agent must still be removed later.
    nixl.add_remote_agent.side_effect = None
    nixl.add_remote_agent.return_value = agent
    with pytest.raises(RuntimeError, match="bad dlist"):
        t.add_remote_peer(b"meta-2", mem_desc)
    nixl.remove_remote_agent.assert_not_called()

    # Once h1 settles, deferred remove_remote_agent still runs, allowing a
    # fresh registration afterwards.
    nixl.check_xfer_state.return_value = "DONE"
    t.release_xfer_handle(h1)
    nixl.remove_remote_agent.assert_called_once_with(agent)
    assert t.add_remote_peer(b"meta-2", mem_desc) == agent


def test_post_read_transfer_failure_parks_partial_handle_and_deregister_defers():
    """If NIXL transfer() raises after posting partial descriptors, NIXL 1.5.2
    caches the error on subsequent check_xfer_state() calls; post_read() must
    fail closed by parking the handle and raising PartialTransferError so
    target blocks, peer metadata, and registered memory stay protected.
    Separately, deregister() must defer deregister_memory() while any tracked
    unparked READ still reports 'PROC'."""
    import vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.nixl as nixl_mod
    from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.base import (
        PartialTransferError,
    )

    nixl = _make_nixl_mock(prep_side_effect=[77, 88])
    nixl.make_prepped_xfer.side_effect = [202, 201]
    states: dict[int, str | Exception] = {
        201: RuntimeError("NIXL_ERR_BACKEND"),
        202: "PROC",
    }

    def check_state(h):
        val = states[h]
        if isinstance(val, Exception):
            raise val
        return val

    nixl.check_xfer_state.side_effect = check_state
    t = _make_transport(nixl)
    mem_desc = serialize_region_layout((0, 4, 64, 0))
    agent = t.add_remote_peer(b"meta", mem_desc)

    h2 = t.post_read([1], agent, [1], notif_msg=b"s:2:b")
    assert h2 == 202

    try:
        # Case 1: transfer() raises and check_xfer_state() keeps raising the
        # cached backend error (NIXL 1.5.2 behavior) -> fails closed, keeping
        # handle 201 parked so blocks and registered memory cannot be reused.
        nixl.transfer.side_effect = RuntimeError("partial ucx failure")
        with pytest.raises(PartialTransferError) as exc_info:
            t.post_read([0], agent, [0], notif_msg=b"s:1:a")
        assert exc_info.value.handle == 201
        assert t.xfer_in_flight(201)
        assert t.region_in_use()

        t.remove_remote_peer(agent)
        nixl.remove_remote_agent.assert_not_called()

        # deregister() with unparked handle 202 still PROC must park & defer.
        t.deregister()
        nixl.deregister_memory.assert_not_called()
        assert t.region_in_use()
        assert t.xfer_in_flight(202)

        # Even after handle 202 settles, cached error on 201 keeps failing
        # closed (peer removal and deregistration remain deferred).
        states[202] = "DONE"
        assert not t.xfer_in_flight(202)
        assert t.xfer_in_flight(201)
        assert t.region_in_use()
        nixl.remove_remote_agent.assert_not_called()
        nixl.deregister_memory.assert_not_called()

        # Once a terminal state is confirmed for 201, cleanup finishes.
        states[201] = "DONE"
        assert not t.region_in_use()
        nixl.remove_remote_agent.assert_called_once_with(agent)
        nixl.deregister_memory.assert_called_once()
    finally:
        if t in nixl_mod._UNSETTLED:
            nixl_mod._UNSETTLED.remove(t)


# ── post_read ─────────────────────────────────────────────────────────────────


def test_post_read_raises_on_index_count_mismatch():
    nixl = _make_nixl_mock(prep_side_effect=[77, 88])
    t = _make_transport(nixl)
    mem_desc = serialize_region_layout((0, 1, 64, 0))
    agent = t.add_remote_peer(b"meta", mem_desc)
    with pytest.raises(ValueError, match="mismatch"):
        t.post_read([0, 1], agent, [5], notif_msg=b"sid")


def test_post_read_calls_make_prepped_xfer_and_transfer():
    nixl = _make_nixl_mock(prep_side_effect=[77, 88])
    t = _make_transport(nixl)
    mem_desc = serialize_region_layout((0, 7, 64, 0))
    agent = t.add_remote_peer(b"meta", mem_desc)
    nixl.make_prepped_xfer.return_value = 999
    handle = t.post_read([0, 1], agent, [5, 6], notif_msg=b"sid")
    nixl.make_prepped_xfer.assert_called_once()
    nixl.transfer.assert_called_once_with(999)
    assert handle == 999


@pytest.mark.parametrize("index", [-1, 2])
def test_post_read_checks_each_remote_index_before_preparation(index):
    nixl = _make_nixl_mock()
    transport = _make_transport(nixl)
    agent = transport.add_remote_peer(b"meta", serialize_region_layout((0, 2, 64, 0)))

    with pytest.raises(ValueError, match="remote block index"):
        transport.post_read([0, 1], agent, [0, index], notif_msg=b"sid")

    nixl.make_prepped_xfer.assert_not_called()
    nixl.transfer.assert_not_called()


def test_add_remote_peer_rolls_back_failed_descriptor_preparation():
    nixl = _make_nixl_mock(prep_side_effect=[77, RuntimeError("prepare"), 88])
    transport = _make_transport(nixl)
    descriptor = serialize_region_layout((0, 1, 64, 0))

    with pytest.raises(RuntimeError, match="prepare"):
        transport.add_remote_peer(b"meta", descriptor)

    nixl.remove_remote_agent.assert_called_once_with("remote-agent-1")
    assert transport.add_remote_peer(b"meta", descriptor) == "remote-agent-1"


def test_failed_post_only_suspends_its_own_peer_until_released():
    from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.base import (
        PartialTransferError,
    )

    nixl = _make_nixl_mock(prep_side_effect=[77, 88, 89])
    nixl.add_remote_agent.side_effect = ["first", "second"]
    nixl.make_prepped_xfer.side_effect = [1, 2]
    nixl.transfer.side_effect = ["ERR", "PROC"]
    nixl.check_xfer_state.return_value = "ERR"
    transport = _make_transport(nixl)
    descriptor = serialize_region_layout((0, 1, 64, 0))
    first = transport.add_remote_peer(b"first", descriptor)
    second = transport.add_remote_peer(b"second", descriptor)
    first_addr = ("peer-a", 1234)
    second_addr = ("peer-b", 1234)

    with pytest.raises(PartialTransferError) as failure:
        transport.post_read([0], first, [0], b"first", peer_addr=first_addr)
    handle = failure.value.handle
    assert transport.xfer_in_flight(handle)
    assert not transport.can_submit_read(first_addr)
    assert transport.can_submit_read(second_addr)
    with pytest.raises(RuntimeError, match="READs suspended"):
        transport.post_read([1], first, [0], b"retry", peer_addr=first_addr)
    assert transport.post_read([1], second, [0], b"second", peer_addr=second_addr) == 2

    nixl.check_xfer_state.return_value = "DONE"
    nixl.release_xfer_handle.side_effect = [RuntimeError("release pending"), None]
    assert transport.xfer_in_flight(handle)
    assert not transport.can_submit_read(first_addr)
    assert not transport.xfer_in_flight(handle)
    assert transport.can_submit_read(first_addr)


def test_post_read_skips_transfer_and_retries_if_lease_expires_during_prep(monkeypatch):
    """If the monotonic clock crosses the producer pin lease during
    make_prepped_xfer(), NixlDataTransport.post_read() must release the
    unsubmitted handle without calling transfer(), and ConsumerSession must
    mark the attempt retryable."""
    import msgspec

    from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.session import (
        PRODUCER_PIN_LEASE_S,
        ConsumerSession,
    )

    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    nixl = _make_nixl_mock(prep_side_effect=[77, 88])

    def slow_make_prepped_xfer(*args, **kwargs):
        clock[0] = 1000.0 + PRODUCER_PIN_LEASE_S + 1.5
        return 42

    nixl.make_prepped_xfer.side_effect = slow_make_prepped_xfer
    t = _make_transport(nixl)

    session = ConsumerSession(
        addr=("127.0.0.1", 1),
        zmq_conn=MagicMock(),
        transport=MagicMock(),
        data=t,
        compat_hash="hash-abc",
    )
    session.start_xfer("h1", [0, 1], deadline=clock[0] + PRODUCER_PIN_LEASE_S)

    clock[0] = 1000.0 + PRODUCER_PIN_LEASE_S - 0.5
    raw_ack = msgspec.msgpack.encode(
        XferAck(
            mm_hash="h1",
            status=XferStatus.OK,
            session_id=session._session_id,
            request_id=1,
            src_block_indices=[2, 3],
            agent_metadata=b"meta",
            mem_descriptor=serialize_region_layout((0, 4, 64, 0)),
        )
    )
    session.poll([raw_ack], clock[0])

    nixl.make_prepped_xfer.assert_called_once()
    nixl.transfer.assert_not_called()
    nixl.release_xfer_handle.assert_called_once_with(42)
    results = session.take_results()
    assert "h1" in results.retryable
    assert not results.tombstoned
    assert not results.completed
    assert not session.has_in_flight()


def test_moriio_post_read_skips_batch_read_if_deadline_expires_during_uid_alloc(
    fake_mori, monkeypatch
):
    """If allocate_transfer_uid() crosses the lease deadline,
    MoRIIODataTransport.post_read() must return None without calling
    batch_read()."""
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    producer = _transport("enc", 7)
    consumer = _transport("dec", 0)
    try:
        agent = consumer.add_remote_peer(
            producer.get_agent_metadata(), producer.get_mem_descriptor()
        )
        session = consumer._peers[agent].session
        called = []
        orig_batch_read = session.batch_read

        def spy_batch_read(*args, **kwargs):
            called.append(args)
            return orig_batch_read(*args, **kwargs)

        session.batch_read = spy_batch_read

        def slow_uid():
            clock[0] = 1030.0
            return 123

        consumer._engine.allocate_transfer_uid = slow_uid
        handle = consumer.post_read(
            [0], agent, [0], notif_msg=b"s:1:h1", deadline=1030.0
        )
        assert handle is None
        assert called == []
    finally:
        consumer.deregister()
        producer.deregister()


# ── release_xfer_handle / deregister ─────────────────────────────────────────


def test_release_xfer_handle_swallows_exceptions():
    t = _make_transport()
    t._nixl.release_xfer_handle.side_effect = RuntimeError("stale")
    t.release_xfer_handle(42)  # must not raise


def test_nixl_in_flight_release_defers_until_terminal_and_quarantines():
    """While check_xfer_state() reports 'PROC', release_xfer_handle() must not
    call NIXL's release (protecting NIXL <= 1.5.2/UCX where releasing an active
    handle can silently succeed while RDMA keeps writing), and must keep target
    blocks quarantined until NIXL reaches a confirmed terminal state."""
    from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.session import (
        _CONSUMER_QUARANTINE_TIMEOUT_S,
    )

    nixl = _make_nixl_mock(prep_side_effect=[77, 88])
    nixl.make_prepped_xfer.return_value = 42
    nixl.check_xfer_state.return_value = "PROC"
    t = _make_transport(nixl)
    agent = t.add_remote_peer(b"meta", serialize_region_layout((0, 4, 64, 0)))

    xfer = ConsumerXfer(
        mm_hash="h1",
        block_indices=[0, 1],
        addr=("127.0.0.1", 1),
        deadline=time.monotonic() + 60,
        data=t,
        consumer_session_id="sess-1",
    )
    assert xfer.handle_ack(
        XferAck(
            mm_hash="h1",
            status=XferStatus.OK,
            session_id="sess-1",
            request_id=1,
            src_block_indices=[2, 3],
            agent_metadata=b"meta",
            mem_descriptor=b"desc",
        ),
        agent,
    )

    # Read times out -> enters quarantine.
    t0 = time.monotonic() + 9999
    assert xfer.poll(t0) == XferState.QUARANTINED

    # Quarantine deadline expires while PROC: NIXL release is deferred and
    # blocks stay held even when NIXL's release_xfer_handle would not raise.
    t1 = t0 + _CONSUMER_QUARANTINE_TIMEOUT_S + 1
    assert xfer.poll(t1) == XferState.QUARANTINED
    nixl.release_xfer_handle.assert_not_called()
    assert t.xfer_in_flight(42)
    assert xfer.poll(t1 + 1) == XferState.QUARANTINED

    # Once NIXL reaches a terminal state, deferred release runs and xfer settles.
    nixl.check_xfer_state.return_value = "DONE"
    assert xfer.poll(t1 + 2) == XferState.SETTLED
    assert not t.xfer_in_flight(42)
    nixl.release_xfer_handle.assert_called_once_with(42)


def test_nixl_check_xfer_state_error_fails_closed_for_quarantine():
    """Status-query exceptions during release or parked-handle polling must
    fail closed and keep the handle quarantined until a terminal state is
    confirmed."""
    nixl = _make_nixl_mock()
    t = _make_transport(nixl)

    # Case 1: check_xfer_state raises before release -> parked & in flight.
    nixl.check_xfer_state.side_effect = RuntimeError("status query failed")
    t.release_xfer_handle(42)
    nixl.release_xfer_handle.assert_not_called()
    assert t.xfer_in_flight(42)
    assert t.region_in_use()

    # Case 2: check_xfer_state raises after release_xfer_handle raises -> parked.
    nixl.check_xfer_state.side_effect = ["DONE", RuntimeError("recheck failed")]
    nixl.release_xfer_handle.side_effect = RuntimeError("release refused")
    t.release_xfer_handle(43)
    nixl.check_xfer_state.side_effect = RuntimeError("still failing")
    assert t.xfer_in_flight(43)
    assert t.region_in_use()

    # Both clear once NIXL reports a confirmed terminal state.
    nixl.check_xfer_state.side_effect = None
    nixl.check_xfer_state.return_value = "DONE"
    nixl.release_xfer_handle.side_effect = None
    assert not t.xfer_in_flight(42)
    assert not t.xfer_in_flight(43)
    assert not t.region_in_use()


def test_nixl_failed_release_on_terminal_handle_does_not_leak_parked():
    nixl = _make_nixl_mock()
    nixl.release_xfer_handle.side_effect = RuntimeError("already released")
    nixl.check_xfer_state.return_value = "DONE"
    t = _make_transport(nixl)

    t.release_xfer_handle(42)
    assert not t.xfer_in_flight(42)
    assert not t.region_in_use()


@pytest.mark.parametrize("use_named_exc", [True, False], ids=["typed", "status-msg"])
def test_nixl_remote_disconnect_releases_and_respects_release_refusal(use_named_exc):
    """When NIXL 1.5.2 caches NIXL_ERR_REMOTE_DISCONNECT on a READ handle,
    release_xfer_handle() and parked-handle polling must attempt NIXL release,
    stay fail-closed if NIXL refuses release, and clear the handle + deferred
    remote-agent removal once NIXL accepts release."""

    class nixlRemoteDisconnectError(RuntimeError):
        pass

    disconnect_exc = (
        nixlRemoteDisconnectError("peer closed")
        if use_named_exc
        else RuntimeError("NIXL_ERR_REMOTE_DISCONNECT")
    )

    nixl = _make_nixl_mock(prep_side_effect=[77, 88])
    nixl.make_prepped_xfer.return_value = 301
    state: list[str | Exception] = ["PROC"]

    def check_state(_handle):
        cur = state[0]
        if isinstance(cur, Exception):
            raise cur
        return cur

    nixl.check_xfer_state.side_effect = check_state
    t = _make_transport(nixl)
    agent = t.add_remote_peer(b"meta", serialize_region_layout((0, 4, 64, 0)))
    handle = t.post_read([0], agent, [0], notif_msg=b"s:1:a")
    t.remove_remote_peer(agent)
    nixl.remove_remote_agent.assert_not_called()

    # Park while PROC (e.g. quarantine timeout expired before disconnect).
    t.release_xfer_handle(handle)
    assert t.xfer_in_flight(handle)
    nixl.release_xfer_handle.assert_not_called()

    # NIXL caches REMOTE_DISCONNECT, but backend refuses release (e.g. post-#2540
    # active-handle retention while draining) -> must fail closed and keep parked.
    state[0] = disconnect_exc
    nixl.release_xfer_handle.side_effect = RuntimeError("NIXL_ERR_REPOST_ACTIVE")
    assert t.xfer_in_flight(handle)
    assert t.region_in_use()
    nixl.remove_remote_agent.assert_not_called()

    # Once NIXL accepts release, handle unparks and deferred removal runs.
    nixl.release_xfer_handle.side_effect = None
    assert not t.xfer_in_flight(handle)
    assert not t.region_in_use()
    nixl.remove_remote_agent.assert_called_once_with(agent)


def test_nixl_partial_post_remote_disconnect_stays_quarantined():
    """If multi-block transfer() itself raises REMOTE_DISCONNECT, NIXL 1.5.2
    sendXferRange() may have submitted an earlier READ without issuing an
    endpoint flush and cached REMOTE_DISCONNECT on the handle. Polling and
    shutdown must fail closed without independent completion evidence."""
    import vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.nixl as nixl_mod
    from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.base import (
        PartialTransferError,
    )

    class nixlRemoteDisconnectError(RuntimeError):
        pass

    disconnect_exc = nixlRemoteDisconnectError("NIXL_ERR_REMOTE_DISCONNECT")
    nixl = _make_nixl_mock(prep_side_effect=[77, 88])
    nixl.make_prepped_xfer.return_value = 401
    nixl.transfer.side_effect = disconnect_exc
    nixl.check_xfer_state.side_effect = disconnect_exc

    t = _make_transport(nixl)
    agent = t.add_remote_peer(b"meta", serialize_region_layout((0, 4, 64, 0)))

    try:
        with pytest.raises(PartialTransferError) as exc_info:
            t.post_read([0, 1], agent, [0, 1], notif_msg=b"s:1:a")
        assert exc_info.value.handle == 401

        t.remove_remote_peer(agent)
        # Repeated status checks keep throwing cached REMOTE_DISCONNECT, yet
        # without a post-time flush fence the handle must stay quarantined.
        assert t.xfer_in_flight(401)
        assert t.xfer_in_flight(401)
        assert t.region_in_use()
        nixl.release_xfer_handle.assert_not_called()
        nixl.remove_remote_agent.assert_not_called()

        # Shutdown must retain registration and keep the transport in _UNSETTLED.
        t.deregister()
        assert t.region_in_use()
        assert t in nixl_mod._UNSETTLED
        nixl.deregister_memory.assert_not_called()
        nixl.release_xfer_handle.assert_not_called()
        nixl.remove_remote_agent.assert_not_called()
    finally:
        if t in nixl_mod._UNSETTLED:
            nixl_mod._UNSETTLED.remove(t)


def test_nixl_unrelated_exception_quoting_remote_disconnect_fails_closed():
    """Only nixlRemoteDisconnectError or an exact NIXL_ERR_REMOTE_DISCONNECT
    RuntimeError may enter the disconnect release path; other exceptions that
    merely quote that token as context must stay fail-closed."""

    class nixlBackendError(RuntimeError):
        pass

    for exc in (
        nixlBackendError("NIXL_ERR_REMOTE_DISCONNECT"),
        RuntimeError("backend failure while handling NIXL_ERR_REMOTE_DISCONNECT"),
        ValueError("NIXL_ERR_REMOTE_DISCONNECT"),
    ):
        nixl = _make_nixl_mock()
        nixl.check_xfer_state.side_effect = exc
        t = _make_transport(nixl)

        t.release_xfer_handle(501)
        assert t.xfer_in_flight(501)
        assert t.region_in_use()
        nixl.release_xfer_handle.assert_not_called()


def test_nixl_deregister_keeps_region_and_mmap_alive_when_in_flight():
    import vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region as esr_mod
    import vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.nixl as nixl_mod
    from vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region import (
        ECSharedRegion,
    )
    from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.nixl import (
        NixlDataTransport,
    )

    nixl = _make_nixl_mock()
    nixl.check_xfer_state.return_value = "PROC"
    region = ECSharedRegion(
        engine_id=str(uuid.uuid4()), num_blocks=4, block_size_bytes=64
    )
    mmap_ref = weakref.ref(region._mmap_obj)
    with (
        patch(f"{_NIXL_PATH}.NixlWrapper", return_value=nixl),
        patch(f"{_NIXL_PATH}.nixl_agent_config", return_value=MagicMock()),
    ):
        t = NixlDataTransport(
            "agent",
            region.blocks.data_ptr(),
            region.num_blocks,
            region.block_size_bytes,
            region.num_blocks * region.block_size_bytes,
            region=region.blocks,
        )
    t._nixl = nixl

    try:
        t.release_xfer_handle(42)
        assert t.region_in_use()

        t.deregister()
        # Memory must remain registered while the RDMA read is still running.
        nixl.deregister_memory.assert_not_called()
        assert t.region_in_use()
        assert t in nixl_mod._UNSETTLED

        region.cleanup(keep_mapping=t.region_in_use())
        assert not os.path.exists(region._mmap_path)

        # Drop all local references to both transport and region: _UNSETTLED
        # (holding transport._region) and _KEPT_MAPPINGS must keep the mmap
        # alive while RDMA may still write into it.
        del t, region
        gc.collect()
        assert mmap_ref() is not None

        # Once the transfer finishes, region_in_use() finishes deregistration
        # automatically before returning False so the caller may safely unmap.
        unsettled = [obj for obj in nixl_mod._UNSETTLED if obj._nixl is nixl]
        assert len(unsettled) == 1
        nixl.check_xfer_state.return_value = "DONE"
        assert not unsettled[0].region_in_use()
        nixl.deregister_memory.assert_called_once()
        assert unsettled[0] not in nixl_mod._UNSETTLED
        # Calling deregister() again afterwards is a safe no-op.
        unsettled[0].deregister()
        nixl.deregister_memory.assert_called_once()
    finally:
        for obj in list(nixl_mod._UNSETTLED):
            if obj._nixl is nixl:
                nixl_mod._UNSETTLED.remove(obj)
        for reg in list(esr_mod._KEPT_MAPPINGS):
            if mmap_ref() is not None and reg._mmap_obj is mmap_ref():
                esr_mod._KEPT_MAPPINGS.remove(reg)
                reg.cleanup(keep_mapping=False)


def test_deregister_swallows_exceptions():
    t = _make_transport()
    t._nixl.deregister_memory.side_effect = RuntimeError("already gone")
    t.deregister()  # must not raise


# ── MoRIIODataTransport ───────────────────────────────────────────────────────
# MoRI-IO is replaced by an in-process fake whose sessions copy bytes between
# registered tensors, so the tests check the bytes a READ moves, the block
# offsets it uses and the completion notification the producer receives.

_BS = 16
_N = 8


class _Status:
    def __init__(self, done: bool = True) -> None:
        self.done = done
        # Completes the transfer when the transport waits for it (deregister()).
        self.complete_on_wait = False

    def Succeeded(self) -> bool:
        return self.done

    def Failed(self) -> bool:
        return False

    def InProgress(self) -> bool:
        return not self.done

    def WaitFor(self, timeout_ms: int) -> int:
        if self.complete_on_wait:
            self.done = True
        return 0


class _MemoryDesc:
    def __init__(self, key: str, tensor: torch.Tensor) -> None:
        self.engine_key = key
        self.data = tensor.data_ptr()

    def pack(self) -> bytes:
        return f"{self.engine_key}|{self.data}".encode()

    @staticmethod
    def unpack(raw: bytes) -> "_MemoryDesc":
        key, data = raw.decode().split("|")
        desc = _MemoryDesc.__new__(_MemoryDesc)
        desc.engine_key, desc.data = key, int(data)
        return desc


class _EngineDesc:
    def __init__(self, key: str) -> None:
        self.key = key

    def pack(self) -> bytes:
        return self.key.encode()

    @staticmethod
    def unpack(raw: bytes) -> "_EngineDesc":
        return _EngineDesc(raw.decode())


class _Session:
    def __init__(self, local: torch.Tensor, remote: torch.Tensor, pending: bool):
        self.local = local.view(-1)
        self.remote = remote.view(-1)
        self.pending = pending
        self.calls: list[tuple[list[int], list[int], list[int]]] = []

    def batch_read(self, local_offsets, remote_offsets, sizes, uid):
        self.calls.append((list(local_offsets), list(remote_offsets), list(sizes)))
        for lo, ro, n in zip(local_offsets, remote_offsets, sizes):
            self.local[lo : lo + n] = self.remote[ro : ro + n]
        return _Status(done=not self.pending)


class _FakeMori:
    """Registry shared by every fake engine in a test."""

    def __init__(self) -> None:
        self.tensors: dict[str, torch.Tensor] = {}
        self.remote_engines: dict[str, set[str]] = {}
        self.pending = False
        self.sessions: list[_Session] = []
        fake = self

        class IOEngine:
            def __init__(self, key, config):
                self.key = key
                fake.remote_engines[key] = set()

            def create_backend(self, backend_type, config):
                pass

            def get_engine_desc(self):
                return _EngineDesc(self.key)

            def register_torch_tensor(self, tensor):
                fake.tensors[self.key] = tensor
                return _MemoryDesc(self.key, tensor)

            def deregister_memory(self, desc):
                fake.tensors.pop(desc.engine_key, None)

            def register_remote_engine(self, desc):
                fake.remote_engines[self.key].add(desc.key)

            def deregister_remote_engine(self, desc):
                fake.remote_engines[self.key].discard(desc.key)

            def create_session(self, local, remote):
                session = _Session(
                    fake.tensors[local.engine_key],
                    fake.tensors[remote.engine_key],
                    fake.pending,
                )
                fake.sessions.append(session)
                return session

            def allocate_transfer_uid(self):
                return 0

        self.IOEngine = IOEngine


@pytest.fixture
def fake_mori(monkeypatch) -> _FakeMori:
    """Stand in for the `mori.io` module, so the tests run without MoRI."""
    fake = _FakeMori()
    # Unsettled transports live for the whole process; keep them per test.
    monkeypatch.setattr(moriio_mod, "_UNSETTLED", [])
    monkeypatch.setattr(
        moriio_mod,
        "mori_io",
        SimpleNamespace(
            IOEngine=fake.IOEngine,
            IOEngineConfig=lambda host, port: None,
            BackendType=SimpleNamespace(RDMA=2),
            PollCqMode=SimpleNamespace(POLLING=0),
            RdmaBackendConfig=lambda *args, **kwargs: (args, kwargs),
            EngineDesc=_EngineDesc,
            MemoryDesc=_MemoryDesc,
        ),
    )
    return fake


def _transport(name: str, fill: int) -> MoRIIODataTransport:
    region = torch.full((_N, _BS), fill, dtype=torch.int8)
    return MoRIIODataTransport(
        agent_name=name,
        region=region,
        block_size_bytes=_BS,
        host="127.0.0.1",
    )


def _drain(producer: MoRIIODataTransport, timeout_s: float = 2.0) -> list[bytes]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        notifs = producer.get_new_notifs()
        if notifs:
            return [m for msgs in notifs.values() for m in msgs]
        time.sleep(0.01)
    return []


def test_merge_segments_coalesces_runs_contiguous_on_both_sides():
    assert _merge_segments([0, 16, 32, 80], [64, 80, 96, 0], 16) == (
        [0, 80],
        [64, 0],
        [48, 16],
    )


def test_merge_segments_splits_when_only_one_side_is_contiguous():
    assert _merge_segments([0, 16], [32, 0], 16) == ([0, 16], [32, 0], [16, 16])


def test_read_moves_requested_blocks_and_notifies_producer(fake_mori):
    producer = _transport("enc", 0)
    consumer = _transport("pf", 0)
    try:
        src = fake_mori.tensors[producer._engine.key]
        for i in range(_N):
            src[i] = i + 1
        agent = consumer.add_remote_peer(
            producer.get_agent_metadata(), producer.get_mem_descriptor()
        )

        handle = consumer.post_read([0, 1, 5], agent, [3, 4, 7], notif_msg=b"s:h1")

        dst = fake_mori.tensors[consumer._engine.key]
        assert dst[0].eq(4).all() and dst[1].eq(5).all() and dst[5].eq(8).all()
        assert dst[2].eq(0).all()
        assert fake_mori.sessions[0].calls == [([0, 80], [48, 112], [32, 16])]
        assert consumer.check_xfer_state(handle) == "DONE"
        assert consumer.check_xfer_state(handle) == "DONE"
        assert _drain(producer) == [b"s:h1"]
        assert _drain(producer, timeout_s=0.2) == []
    finally:
        consumer.deregister()
        producer.deregister()


def test_mem_descriptor_size_does_not_grow_with_the_region(fake_mori):
    small = _transport("enc", 0)
    large = MoRIIODataTransport(
        agent_name="enc2",
        region=torch.zeros((64 * _N, _BS), dtype=torch.int8),
        block_size_bytes=_BS,
        host="127.0.0.1",
    )
    try:
        assert len(large.get_mem_descriptor()) == len(small.get_mem_descriptor())
        assert deserialize_mem_descriptor(large.get_mem_descriptor()) == [
            (large._base, _BS, 0)
        ]
    finally:
        large.deregister()
        small.deregister()


def test_released_in_flight_handle_is_kept_until_it_finishes(fake_mori):
    fake_mori.pending = True
    producer = _transport("enc", 1)
    consumer = _transport("pf", 0)
    try:
        agent = consumer.add_remote_peer(
            producer.get_agent_metadata(), producer.get_mem_descriptor()
        )
        handle = consumer.post_read([0], agent, [0], notif_msg=b"s:h1")
        assert consumer.check_xfer_state(handle) == "PROC"

        consumer.release_xfer_handle(handle)
        assert consumer._parked == [handle]

        handle.status.done = True
        consumer.get_new_notifs()
        assert consumer._parked == []
    finally:
        consumer.deregister()
        producer.deregister()


def test_timed_out_read_keeps_its_blocks_until_it_finishes(fake_mori):
    """MoRI-IO cannot cancel a READ, so its blocks stay reserved past the
    quarantine deadline until the READ ends."""
    fake_mori.pending = True
    producer = _transport("enc", 1)
    consumer = _transport("pf", 0)
    try:
        agent = consumer.add_remote_peer(
            producer.get_agent_metadata(), producer.get_mem_descriptor()
        )
        xfer = ConsumerXfer(
            mm_hash="h1",
            block_indices=[0],
            addr=("127.0.0.1", 1),
            deadline=0.0,
            data=consumer,
            consumer_session_id="s",
        )
        ack = XferAck(
            mm_hash="h1", status=XferStatus.OK, session_id="s", src_block_indices=[0]
        )
        assert xfer.handle_ack(ack, agent)
        assert xfer.transfer_handle is not None
        status = xfer.transfer_handle.status
        now = time.monotonic()

        assert xfer.poll(now + 1_000) == XferState.QUARANTINED  # READ timed out
        assert xfer.poll(now + 10_000) == XferState.QUARANTINED  # quarantine too
        assert consumer.xfer_in_flight(consumer._parked[0])
        assert xfer.poll(now + 10_001) == XferState.QUARANTINED

        status.done = True
        assert xfer.poll(now + 10_002) == XferState.SETTLED
    finally:
        consumer.deregister()
        producer.deregister()


def test_remove_remote_peer_deregisters_engine_and_rejects_reads(fake_mori):
    producer = _transport("enc", 1)
    consumer = _transport("pf", 0)
    try:
        agent = consumer.add_remote_peer(
            producer.get_agent_metadata(), producer.get_mem_descriptor()
        )
        notify = consumer._peers[agent].notify
        consumer.remove_remote_peer(agent)
        assert agent not in fake_mori.remote_engines[consumer._engine.key]
        assert notify.closed
        with pytest.raises(KeyError):
            consumer.post_read([0], agent, [0], notif_msg=b"s:h1")
    finally:
        consumer.deregister()
        producer.deregister()


def test_reregistering_restarted_producers_leaves_no_stale_sockets(fake_mori):
    """Each producer restart advertises a new endpoint; old sockets must go."""
    consumer = _transport("pf", 0)
    producers = []
    try:
        sockets = []
        for _ in range(3):
            producer = _transport("enc", 1)
            producers.append(producer)
            agent = consumer.add_remote_peer(
                producer.get_agent_metadata(), producer.get_mem_descriptor()
            )
            sockets.append(consumer._peers[agent].notify)
            consumer.remove_remote_peer(agent)
        assert consumer._peers == {}
        assert all(sock.closed for sock in sockets)
    finally:
        consumer.deregister()
        for producer in producers:
            producer.deregister()


def test_deregister_waits_for_parked_read_before_releasing_memory(fake_mori):
    fake_mori.pending = True
    producer = _transport("enc", 1)
    consumer = _transport("pf", 0)
    try:
        agent = consumer.add_remote_peer(
            producer.get_agent_metadata(), producer.get_mem_descriptor()
        )
        handle = consumer.post_read([0], agent, [0], notif_msg=b"s:h1")
        consumer.release_xfer_handle(handle)
        handle.status.complete_on_wait = True

        consumer.deregister()

        assert consumer._engine.key not in fake_mori.tensors
        assert consumer._parked == []
        assert not consumer.region_in_use()
        assert moriio_mod._UNSETTLED == []
    finally:
        producer.deregister()


def test_deregister_keeps_region_registered_while_read_is_in_flight(fake_mori):
    fake_mori.pending = True
    producer = _transport("enc", 1)
    consumer = _transport("pf", 0)
    try:
        agent = consumer.add_remote_peer(
            producer.get_agent_metadata(), producer.get_mem_descriptor()
        )
        handle = consumer.post_read([0], agent, [0], notif_msg=b"s:h1")
        consumer.release_xfer_handle(handle)

        consumer.deregister()

        # The DMA may still target the region: registration and handle stay.
        assert consumer._engine.key in fake_mori.tensors
        assert consumer._parked == [handle]
        assert consumer.region_in_use()

        # ...and outlive every reference the caller holds.
        alive = weakref.ref(consumer)
        status = weakref.ref(handle.status)
        del consumer, handle
        gc.collect()
        assert alive() is not None and status() is not None
        (kept,) = moriio_mod._UNSETTLED
        assert kept is alive()
    finally:
        producer.deregister()


def test_scheduler_builds_moriio_transport_from_extra_config(fake_mori, monkeypatch):
    """ec_transport=moriio must reach the scheduler's data plane."""
    import uuid

    from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
    from vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region import (
        ECSharedRegion,
    )
    from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import (
        scheduler as sched_mod,
    )
    from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler.scheduler import (
        ECCPUScheduler,
    )

    region = ECSharedRegion(
        engine_id="eng-" + str(uuid.uuid4()), num_blocks=_N, block_size_bytes=_BS
    )
    monkeypatch.setattr(sched_mod, "create_ec_shared_region", lambda cfg: region)
    monkeypatch.setenv("VLLM_EC_SIDE_CHANNEL_HOST", "127.0.0.1")
    cfg = create_ec_vllm_config(ec_role="ec_consumer")
    cfg.model_config.hf_config = None
    cfg.model_config.get_inputs_embeds_size.return_value = 8
    cfg.model_config.model = "test-model"
    cfg.ec_transfer_config.ec_connector_extra_config.update(
        ec_enable_nixl=True, ec_transport="moriio"
    )

    s = ECCPUScheduler(cfg)
    try:
        assert isinstance(s._data, MoRIIODataTransport)
        assert fake_mori.tensors[s._data._engine.key].data_ptr() == (
            region.blocks.data_ptr()
        )
    finally:
        s.shutdown()


def _moriio_scheduler(monkeypatch, region):
    from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
    from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import (
        scheduler as sched_mod,
    )
    from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler.scheduler import (
        ECCPUScheduler,
    )

    monkeypatch.setattr(sched_mod, "create_ec_shared_region", lambda cfg: region)
    monkeypatch.setenv("VLLM_EC_SIDE_CHANNEL_HOST", "127.0.0.1")
    cfg = create_ec_vllm_config(ec_role="ec_consumer")
    cfg.model_config.hf_config = None
    cfg.model_config.get_inputs_embeds_size.return_value = 8
    cfg.model_config.model = "test-model"
    cfg.ec_transfer_config.ec_connector_extra_config.update(
        ec_enable_nixl=True, ec_transport="moriio"
    )
    return ECCPUScheduler(cfg)


def _region():
    from vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region import (
        ECSharedRegion,
    )

    return ECSharedRegion(
        engine_id="eng-" + str(uuid.uuid4()), num_blocks=_N, block_size_bytes=_BS
    )


def test_scheduler_shutdown_unmaps_region_once_reads_settle(fake_mori, monkeypatch):
    region = _region()
    s = _moriio_scheduler(monkeypatch, region)
    s.shutdown()
    assert region._mmap_obj is None
    assert moriio_mod._UNSETTLED == []


def test_scheduler_shutdown_keeps_unsettled_read_target_alive(fake_mori, monkeypatch):
    """A READ still in flight at shutdown must not lose its transport, status
    or destination memory when the scheduler lets go of them."""
    from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.protocol import (
        XferAck,
        XferStatus,
    )
    from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.session import (
        ConsumerSession,
    )

    fake_mori.pending = True
    producer = _transport("enc", 7)
    region = _region()
    s = _moriio_scheduler(monkeypatch, region)
    try:
        # A consumer session with one READ in flight, as admission leaves it.
        entry = s._cache.alloc("h1", 1)
        assert entry is not None
        (target_block,) = entry.block_ids
        session = ConsumerSession(
            addr=("127.0.0.1", 1),
            zmq_conn=MagicMock(),
            transport=MagicMock(),
            data=s._data,
            compat_hash=s._compat_hash,
        )
        s._sessions[session.addr] = session
        session.start_xfer("h1", [target_block], deadline=time.monotonic() + 60)
        session._dispatch_ack(
            XferAck(
                mm_hash="h1",
                status=XferStatus.OK,
                session_id=session._session_id,
                request_id=1,
                src_block_indices=[0],
                agent_metadata=producer.get_agent_metadata(),
                mem_descriptor=producer.get_mem_descriptor(),
            )
        )
        (xfer,) = session._xfers.values()
        assert xfer.transfer_handle is not None
        transport = weakref.ref(s._data)
        status = weakref.ref(xfer.transfer_handle.status)
        path = region._mmap_path
        s._on_peer_down(session.addr)
        assert s.has_pending_push_work()
        assert s._cache.alloc("save", 1) is not None
        s.request_shutdown()
        assert s.has_pending_push_work()
        s._cache.mark_ready("save")
        assert not s.has_pending_push_work()
        assert s._cache.get("h1") is entry
        del session, xfer

        s.shutdown()
        del s
        gc.collect()

        # The transport, the READ's status and its target memory all survive.
        assert transport() is not None and status() is not None
        (kept,) = moriio_mod._UNSETTLED
        assert kept is transport()
        assert region._mmap_obj is not None and not region._mmap_obj.closed
        assert region.blocks[target_block].eq(7).all()
        # Only the file name is gone.
        assert not os.path.exists(path)
    finally:
        # Let the test process release what a real one would keep until exit.
        import vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region as esr_mod

        moriio_mod._UNSETTLED.clear()
        esr_mod._KEPT_MAPPINGS.clear()
        fake_mori.sessions.clear()  # the fake's sessions hold views of the region
        fake_mori.tensors.clear()
        gc.collect()
        region.cleanup()
        producer.deregister()
