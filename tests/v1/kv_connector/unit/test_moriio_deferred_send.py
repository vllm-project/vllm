# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoRIIO READ transfers wait for a release acknowledgement after timeout."""

import time
from unittest.mock import Mock

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.moriio import (
    moriio_connector as mc,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from .moriio.test_moriio_connector import create_vllm_config
from .moriio.test_moriio_tp_ack import (
    _PolledStatus,
    _worker_with_failed_and_pending_read,
)
from .utils import create_request, make_kv_cache_config


@pytest.fixture
def sched(request):
    config = create_vllm_config(
        role=getattr(request, "param", "kv_producer"), read_mode=True
    )
    connector = mc.MoRIIOConnector(
        config,
        mc.KVConnectorRole.SCHEDULER,
        make_kv_cache_config(block_size=16, num_blocks=1024),
    )
    try:
        assert connector.connector_scheduler is not None
        yield connector.connector_scheduler
    finally:
        connector.shutdown()


def _defer(sched, i=0):
    request = create_request(request_id=i, do_remote_decode=True)
    assert request.kv_transfer_params is not None
    transfer_id = f"tid-{i}"
    request.kv_transfer_params["transfer_id"] = transfer_id
    sched.map_request_id(request.request_id, transfer_id)
    request.status = RequestStatus.FINISHED_LENGTH_CAPPED
    deferred, _ = sched.request_finished(request, [[i + 1]])
    assert deferred
    return request.request_id


def _advance_clock(monkeypatch, seconds):
    clock = Mock(wraps=time)
    clock.monotonic.return_value = time.monotonic() + seconds
    monkeypatch.setattr(mc, "time", clock)


def test_expired_deferred_send_is_not_finished_sending(sched, monkeypatch):
    rid = _defer(sched)
    _advance_clock(monkeypatch, sched._defer_timeout + 1)
    output = KVConnectorOutput()
    sched.update_connector_output(output)

    assert output.finished_sending is None
    assert rid in sched._deferred_send_deadlines
    assert sched.request_id_to_transfer_id == {rid: "tid-0"}
    assert rid in sched._stale_deferred_sends
    assert sched.transfer_id_to_request_id == {"tid-0": rid}


def test_lost_acks_retain_all_deferred_entries_and_mappings(sched, monkeypatch):
    n = 1000
    requests = [_defer(sched, i) for i in range(n)]
    _advance_clock(monkeypatch, sched._defer_timeout + 1)
    output = KVConnectorOutput()
    sched.update_connector_output(output)

    assert output.finished_sending is None
    assert len(sched._deferred_send_deadlines) == n
    assert len(sched.request_id_to_transfer_id) == n
    assert len(sched.transfer_id_to_request_id) == n
    assert len(sched._stale_deferred_sends) == n

    rid = requests[7]
    ack_output = KVConnectorOutput(finished_sending={rid})
    sched.update_connector_output(ack_output)

    assert ack_output.finished_sending == {rid}
    assert rid not in sched._deferred_send_deadlines
    assert rid not in sched.request_id_to_transfer_id
    assert "tid-7" not in sched.transfer_id_to_request_id
    assert len(sched._deferred_send_deadlines) == n - 1
    assert len(sched.request_id_to_transfer_id) == n - 1
    assert len(sched.transfer_id_to_request_id) == n - 1


@pytest.mark.parametrize("late", [False, True])
def test_ack_still_surfaces_deferred_send_for_free(sched, monkeypatch, late):
    rid = _defer(sched)
    if late:
        _advance_clock(monkeypatch, sched._defer_timeout + 1)
        stale_output = KVConnectorOutput()
        sched.update_connector_output(stale_output)
        assert stale_output.finished_sending is None
        assert rid in sched._stale_deferred_sends

    output = KVConnectorOutput(finished_sending={rid})
    sched.update_connector_output(output)

    assert output.finished_sending == {rid}
    assert rid not in sched._deferred_send_deadlines
    assert rid not in sched._stale_deferred_sends
    assert sched.request_id_to_transfer_id == {}
    assert sched.transfer_id_to_request_id == {}


@pytest.mark.parametrize("sched", ["kv_consumer"], indirect=True)
def test_consumer_is_noop_for_deferred_send_reap(sched, monkeypatch):
    rid = _defer(sched)
    _advance_clock(monkeypatch, sched._defer_timeout + 1)
    output = KVConnectorOutput()
    sched.update_connector_output(output)
    assert output.finished_sending is None
    assert rid in sched._deferred_send_deadlines
    assert not sched._stale_deferred_sends


def test_timed_out_read_does_not_release_producer_blocks(monkeypatch):
    worker = _worker_with_failed_and_pending_read(False, _PolledStatus(), monkeypatch)
    # Drain the failed read, leaving only the in-flight transfer.
    assert worker._pop_done_transfers() == set()
    assert worker.get_block_ids_with_load_errors() == {1, 2}
    notify = Mock()
    monkeypatch.setattr(worker.moriio_wrapper, "send_notify", notify)
    _advance_clock(monkeypatch, worker.moriio_config.recv_abort_timeout + 1)

    assert worker._pop_done_transfers() == set()
    notify.assert_not_called()
    assert worker.get_block_ids_with_load_errors() == {3, 4}
    assert worker._recving_transfers == {}
    assert worker._recving_transfers_callback_addr == {}
    assert worker._recving_transfers_start == {}
