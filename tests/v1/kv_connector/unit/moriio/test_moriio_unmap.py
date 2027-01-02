# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MoRIIO request mappings and aborted WRITE receive cleanup.

vLLM's input_processor mutates a request_id after the connector has stored it
(e.g. `cmpl-abc-0` -> `cmpl-abc-0-956053a4`), so an exact-match unmap can
miss. These tests cover the stable-`transfer_id` fallback that handles that
case (and the clean exact-match and miss paths).

WRITE abort cases use the CPU scheduler with simulated completion notifications.
"""

from unittest.mock import MagicMock

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.moriio import (
    moriio_connector as mc,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    MoRIIOMode,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector import (
    MoRIIOConnector,
    MoRIIOConnectorScheduler,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import RequestStatus

from ..utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    make_kv_cache_config,
)
from .test_moriio_connector import _setup_kv_transfer_request
from .test_moriio_connector import create_vllm_config as create_moriio_config


@pytest.fixture
def connector(request):
    config = create_moriio_config(role=getattr(request, "param", "kv_producer"))
    client = MoRIIOConnector(
        config, mc.KVConnectorRole.SCHEDULER, make_kv_cache_config(block_size=16)
    )
    try:
        assert client.connector_scheduler is not None
        yield client.connector_scheduler
    finally:
        client.shutdown()


def test_exact_match_unmap_clears_both_tables(connector):
    connector.map_request_id("rid-1", "tid-1")
    connector.unmap_request_id("rid-1")
    assert connector.request_id_to_transfer_id == {}
    assert connector.transfer_id_to_request_id == {}


def test_unmap_via_transfer_id_after_request_id_mutation(connector):
    # Connector stores the ORIGINAL request_id at map time.
    connector.map_request_id("cmpl-abc-0", "tid-42")
    # input_processor later mutates the rid; exact match would miss, so the
    # stable transfer_id is used to find and clear the original entry.
    connector.unmap_request_id("cmpl-abc-0-956053a4", transfer_id="tid-42")
    assert connector.request_id_to_transfer_id == {}
    assert connector.transfer_id_to_request_id == {}


def test_unmap_miss_is_noop_and_does_not_raise(connector):
    connector.map_request_id("rid-1", "tid-1")
    # Unknown rid and unknown/None transfer_id: must not raise, must not touch
    # the existing (unrelated) mapping.
    connector.unmap_request_id("rid-unknown", transfer_id=None)
    connector.unmap_request_id("rid-unknown", transfer_id="tid-unknown")
    assert connector.request_id_to_transfer_id == {"rid-1": "tid-1"}
    assert connector.transfer_id_to_request_id == {"tid-1": "rid-1"}


def test_exact_match_preferred_over_transfer_id_fallback(connector):
    connector.map_request_id("rid-1", "tid-1")
    # Exact rid is present, so it is removed directly even if a transfer_id is
    # also supplied; no stale entries left behind.
    connector.unmap_request_id("rid-1", transfer_id="tid-1")
    assert connector.request_id_to_transfer_id == {}
    assert connector.transfer_id_to_request_id == {}


def test_duplicate_transfer_id_keeps_first_owner(connector):
    assert connector.map_request_id("rid-a", "tid-shared") is True
    assert connector.map_request_id("rid-b", "tid-shared") is False
    assert connector.transfer_id_to_request_id == {"tid-shared": "rid-a"}
    assert connector.request_id_to_transfer_id == {"rid-a": "tid-shared"}


def test_same_request_transfer_id_map_is_idempotent(connector):
    assert connector.map_request_id("rid-a", "tid-a") is True
    assert connector.map_request_id("rid-a", "tid-a") is True
    assert connector.transfer_id_to_request_id == {"tid-a": "rid-a"}
    assert connector.request_id_to_transfer_id == {"rid-a": "tid-a"}


def test_transfer_id_can_be_reused_after_owner_unmaps(connector):
    connector.map_request_id("rid-a", "tid-shared")
    connector.unmap_request_id("rid-a")
    assert connector.map_request_id("rid-b", "tid-shared") is True
    assert connector.transfer_id_to_request_id == {"tid-shared": "rid-b"}
    assert connector.request_id_to_transfer_id == {"rid-b": "tid-shared"}


def test_colliding_unmap_does_not_clear_live_owner(connector):
    connector.map_request_id("rid-a", "tid-shared")
    connector.unmap_request_id("rid-b", transfer_id="tid-shared")
    assert connector.transfer_id_to_request_id == {"tid-shared": "rid-a"}
    assert connector.request_id_to_transfer_id == {"rid-a": "tid-shared"}


def test_prefixed_colliding_unmap_does_not_clear_live_owner(connector):
    """A colliding request id that only starts with the owner id is not
    the input_processor `-{8 hex}` suffix and must not unmap the owner."""
    assert connector.map_request_id("cmpl-owner", "tid-shared") is True
    assert (
        connector.map_request_id("cmpl-owner-attacker-12345678", "tid-shared") is False
    )

    connector.unmap_request_id(
        "cmpl-owner-attacker-12345678",
        transfer_id="tid-shared",
    )

    assert connector.transfer_id_to_request_id == {"tid-shared": "cmpl-owner"}
    assert connector.request_id_to_transfer_id == {"cmpl-owner": "tid-shared"}


@pytest.mark.parametrize("connector", ["kv_producer", "kv_consumer"], indirect=True)
def test_colliding_alloc_does_not_stage_transfer(connector):
    connector.map_request_id("rid-a", "tid-shared")
    request = create_request(
        do_remote_decode=connector.is_producer,
        do_remote_prefill=not connector.is_producer,
        num_remote_blocks=2,
    )
    _setup_kv_transfer_request(request, fake_transfer_id="tid-shared")
    if not connector.is_producer:
        assert request.kv_transfer_params is not None
        request.kv_transfer_params["remote_block_ids"] = [1, 2]
    blocks = KVCacheBlocks(([KVCacheBlock(1), KVCacheBlock(2)],))

    connector.update_state_after_alloc(
        request, blocks, 0 if connector.is_producer else 16
    )

    assert connector.transfer_id_to_request_id == {"tid-shared": "rid-a"}
    assert request.request_id not in connector.request_id_to_transfer_id
    assert not connector._reqs_need_save
    assert not connector._reqs_need_recv
    assert not connector._req_kv_params


def test_unique_transfer_id_still_stages_producer_save(connector):
    request = create_request(do_remote_decode=True)
    _setup_kv_transfer_request(request, fake_transfer_id="tid-a")
    blocks = KVCacheBlocks(([KVCacheBlock(7), KVCacheBlock(8)],))

    connector.update_state_after_alloc(request, blocks, 0)

    assert connector.transfer_id_to_request_id == {"tid-a": request.request_id}
    assert connector._reqs_need_save[request.request_id][1] == blocks.get_block_ids()
    assert connector._req_kv_params[request.request_id]["transfer_id"] == "tid-a"


def test_producer_completion_stays_on_first_transfer_owner(connector):
    connector.map_request_id("rid-a", "tid-shared")
    connector.map_request_id("rid-b", "tid-shared")
    metadata = connector.build_connector_meta(SchedulerOutput.make_empty())
    owners = metadata.transfer_id_to_request_id
    completed: set[str] = set()
    resolved = mc.resolve_moriio_transfer_ack("tid-shared", 1, owners, {}, completed)

    assert resolved == "tid-shared"
    assert owners[resolved] == "rid-a"
    assert completed == {"tid-shared"}


class _Wrapper:
    def __init__(self):
        self.write_done: set[str] = set()

    def pop_finished_write_req_ids(self):
        done, self.write_done = self.write_done, set()
        return done

    def shutdown(self):
        pass


def _worker(wrapper):
    worker = mc.MoRIIOConnectorWorker.__new__(mc.MoRIIOConnectorWorker)
    worker.is_producer = False
    worker.mode = MoRIIOMode.WRITE
    worker.moriio_wrapper = wrapper
    worker.transfer_id_to_request_id = {}
    worker._unmatched_write_completions = set()
    return worker


def _step(scheduler, worker):
    out = scheduler.schedule()
    metadata = out.kv_connector_metadata
    worker.transfer_id_to_request_id = metadata.transfer_id_to_request_id.copy()
    _, done_recving = worker.get_finished()
    scheduled = [scheduler.requests[r] for r in out.num_scheduled_tokens]
    result = create_model_runner_output(
        reqs=scheduled, finished_recving=done_recving or None
    )
    scheduler.update_from_output(out, result)


def _moriio_scheduler(scheduler) -> MoRIIOConnectorScheduler:
    assert isinstance(scheduler.connector, MoRIIOConnector)
    assert scheduler.connector.connector_scheduler is not None
    return scheduler.connector.connector_scheduler


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("completion_before_abort", "rejection_notice"),
    [(False, False), (True, False), (False, True)],
)
def test_write_consumer_abort_while_waiting(
    monkeypatch, completion_before_abort, rejection_notice
):
    scheduler = create_scheduler(create_moriio_config(role="kv_consumer"))
    connector = _moriio_scheduler(scheduler)
    monkeypatch.setattr(connector, "send_notify_block", lambda **kw: None)
    release = MagicMock()
    monkeypatch.setattr(connector, "_send_transfer_release", release)
    manager = scheduler.kv_cache_manager
    free_before = manager.get_num_free_blocks()
    transfer_id = "xfer-abort"

    num_tokens = 4 * scheduler.block_size
    request = create_request(num_tokens=num_tokens, do_remote_prefill=True)
    _setup_kv_transfer_request(request, fake_transfer_id=transfer_id)
    scheduler.add_request(request)
    wrapper = _Wrapper()
    worker = _worker(wrapper)

    _step(scheduler, worker)
    request_id = request.request_id
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    held_free = manager.get_num_free_blocks()
    assert held_free < free_before

    if not completion_before_abort:
        scheduler.finish_requests(request_id, RequestStatus.FINISHED_ABORTED)
        _step(scheduler, worker)
        assert request_id in scheduler.requests
        assert manager.get_num_free_blocks() == held_free
        assert connector.transfer_id_to_request_id == {transfer_id: request_id}
        assert connector.request_id_to_transfer_id == {request_id: transfer_id}

        if rejection_notice:
            # Non-streaming rejection cleanup submits a new request with the
            # original frontend params, before the late WRITE completes.
            rejected = create_request(num_tokens=1, do_remote_prefill=True)
            _setup_kv_transfer_request(rejected, fake_transfer_id=transfer_id)
            assert rejected.request_id != request_id
            scheduler.add_request(rejected)
            scheduler.finish_requests(
                rejected.request_id, RequestStatus.FINISHED_ABORTED
            )
            release.assert_not_called()
            assert rejected.request_id not in scheduler.requests
            assert connector.transfer_id_to_request_id == {transfer_id: request_id}
            assert connector.request_id_to_transfer_id == {request_id: transfer_id}
            assert manager.get_num_free_blocks() == held_free

    wrapper.write_done.add(transfer_id)
    _step(scheduler, worker)
    if completion_before_abort:
        scheduler.finish_requests(request_id, RequestStatus.FINISHED_ABORTED)

    assert request_id not in scheduler.requests
    assert not connector.transfer_id_to_request_id
    assert not connector.request_id_to_transfer_id
    assert not connector._write_recvs_in_flight
    assert not worker._unmatched_write_completions
    assert manager.get_num_free_blocks() == free_before


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_write_consumer_rejection_without_receive_releases_prefill(monkeypatch):
    scheduler = create_scheduler(create_moriio_config(role="kv_consumer"))
    connector = _moriio_scheduler(scheduler)
    release = MagicMock()
    monkeypatch.setattr(connector, "_send_transfer_release", release)
    manager = scheduler.kv_cache_manager
    free_before = manager.get_num_free_blocks()
    request = create_request(num_tokens=1, do_remote_prefill=True)
    _setup_kv_transfer_request(request, fake_transfer_id="xfer-rejected")

    scheduler.add_request(request)
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)

    release.assert_called_once_with("xfer-rejected", "127.0.0.1", 4789)
    assert request.request_id not in scheduler.requests
    assert not connector.transfer_id_to_request_id
    assert not connector.request_id_to_transfer_id
    assert not connector._write_recvs_in_flight
    assert manager.get_num_free_blocks() == free_before


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("already_in_flight", [False, True])
def test_write_allocation_without_remote_prefill_preserves_receive_tracking(
    already_in_flight, monkeypatch
):
    scheduler = create_scheduler(create_moriio_config(role="kv_consumer"))
    connector = _moriio_scheduler(scheduler)
    request = create_request(num_tokens=16, do_remote_prefill=True)
    _setup_kv_transfer_request(request, fake_transfer_id="xfer-local")
    assert request.kv_transfer_params is not None
    request.kv_transfer_params["do_remote_prefill"] = False
    pending = {request.request_id: False} if already_in_flight else {}
    connector._write_recvs_in_flight.update(pending)
    send_notify_block = MagicMock()
    monkeypatch.setattr(connector, "send_notify_block", send_notify_block)

    connector.update_state_after_alloc(request, MagicMock(), num_external_tokens=16)

    assert connector._write_recvs_in_flight == pending
    assert connector.transfer_id_to_request_id == {"xfer-local": request.request_id}
    send_notify_block.assert_not_called()
