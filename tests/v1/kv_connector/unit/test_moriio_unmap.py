# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MoRIIOConnectorScheduler.{map,unmap}_request_id.

vLLM's input_processor mutates a request_id after the connector has stored it
(e.g. ``cmpl-abc-0`` -> ``cmpl-abc-0-956053a4``), so an exact-match unmap can
miss. These tests cover the stable-``transfer_id`` fallback that handles that
case (and the clean exact-match and miss paths).

Direct map/unmap cases use a lightweight stand-in. Rejection-cleanup cases
exercise the real scheduler, allocator, and ZMQ control messages.
"""

from types import SimpleNamespace

import msgpack
import pytest
import zmq
from transformers import OPTConfig

from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    get_role,
    set_role,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector import (
    MoRIIOConnectorScheduler,
)
from vllm.v1.request import RequestStatus

from .utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)

_map = MoRIIOConnectorScheduler.map_request_id
_unmap = MoRIIOConnectorScheduler.unmap_request_id


def _sched():
    return SimpleNamespace(
        transfer_id_to_request_id={},
        request_id_to_transfer_id={},
    )


def test_exact_match_unmap_clears_both_tables():
    s = _sched()
    _map(s, "rid-1", "tid-1")
    _unmap(s, "rid-1")
    assert s.request_id_to_transfer_id == {}
    assert s.transfer_id_to_request_id == {}


def test_unmap_via_transfer_id_after_request_id_mutation():
    s = _sched()
    # Connector stores the ORIGINAL request_id at map time.
    _map(s, "cmpl-abc-0", "tid-42")
    # input_processor later mutates the rid; exact match would miss, so the
    # stable transfer_id is used to find and clear the original entry.
    _unmap(s, "cmpl-abc-0-956053a4", transfer_id="tid-42")
    assert s.request_id_to_transfer_id == {}
    assert s.transfer_id_to_request_id == {}


def test_unmap_miss_is_noop_and_does_not_raise():
    s = _sched()
    _map(s, "rid-1", "tid-1")
    # Unknown rid and unknown/None transfer_id: must not raise, must not touch
    # the existing (unrelated) mapping.
    _unmap(s, "rid-unknown", transfer_id=None)
    _unmap(s, "rid-unknown", transfer_id="tid-unknown")
    assert s.request_id_to_transfer_id == {"rid-1": "tid-1"}
    assert s.transfer_id_to_request_id == {"tid-1": "rid-1"}


def test_exact_match_preferred_over_transfer_id_fallback():
    s = _sched()
    _map(s, "rid-1", "tid-1")
    # Exact rid is present, so it is removed directly even if a transfer_id is
    # also supplied; no stale entries left behind.
    _unmap(s, "rid-1", transfer_id="tid-1")
    assert s.request_id_to_transfer_id == {}
    assert s.transfer_id_to_request_id == {}


@pytest.fixture
def write_receiver(tmp_path):
    """Real scheduler/allocator and a local ZMQ producer control endpoint."""
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    role = get_role()
    with zmq.Context() as context, context.socket(zmq.ROUTER) as producer:
        port = producer.bind_to_random_port("tcp://127.0.0.1")
        config = create_vllm_config(
            model=str(tmp_path),
            kv_connector="MoRIIOConnector",
            kv_connector_extra_config={"read_mode": False, "backend": "rdma"},
        )
        scheduler = create_scheduler(config, num_blocks=32)
        try:
            yield scheduler, producer, port
        finally:
            scheduler.shutdown()
            set_role(role)


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("abort_before_rejection", [False, True])
def test_rejection_preserves_admitted_write_receive(
    write_receiver, abort_before_rejection
):
    scheduler, producer, port = write_receiver
    connector = scheduler.connector.connector_scheduler
    pool = scheduler.kv_cache_manager.block_pool
    free_before = pool.get_num_free_blocks()
    params = dict(
        do_remote_prefill=True,
        do_remote_decode=False,
        transfer_id="admitted-write",
        remote_host="127.0.0.1",
        remote_notify_port=port,
        remote_tp_size=1,
        remote_dp_size=1,
    )
    owner = create_request(num_tokens=64)
    owner.kv_transfer_params = dict(params)
    scheduler.add_request(owner)
    output = scheduler.schedule()
    scheduler.update_from_output(output, create_model_runner_output([]))
    assert owner.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert producer.poll(1000)
    notification = msgpack.loads(producer.recv_multipart()[-1])
    assert notification["type"] == "remote_blocks"
    held_free = pool.get_num_free_blocks()
    assert held_free < free_before

    if abort_before_rejection:
        scheduler.finish_requests(owner.request_id, RequestStatus.FINISHED_ABORTED)

    rejected = create_request(num_tokens=1)
    rejected.kv_transfer_params = dict(params)
    scheduler.add_request(rejected)
    scheduler.finish_requests(rejected.request_id, RequestStatus.FINISHED_ABORTED)
    assert rejected.request_id not in scheduler.requests
    assert connector.transfer_id_to_request_id == {"admitted-write": owner.request_id}
    assert connector.request_id_to_transfer_id == {owner.request_id: "admitted-write"}
    assert pool.get_num_free_blocks() == held_free
    assert not producer.poll(50), "Rejection cleanup released an in-flight WRITE"

    # Worker completions must still resolve the admitted owner via metadata.
    output = scheduler.schedule()
    completed = output.kv_connector_metadata.transfer_id_to_request_id["admitted-write"]
    scheduler.update_from_output(
        output, create_model_runner_output([], finished_recving={completed})
    )
    if not abort_before_rejection:
        scheduler.finish_requests(owner.request_id, RequestStatus.FINISHED_ABORTED)
    assert owner.request_id not in scheduler.requests
    assert not connector.transfer_id_to_request_id
    assert not connector.request_id_to_transfer_id
    assert not connector._pending_write_receives
    assert pool.get_num_free_blocks() == free_before


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_rejection_without_admitted_receive_releases_producer(write_receiver):
    scheduler, producer, port = write_receiver
    pool = scheduler.kv_cache_manager.block_pool
    free_before = pool.get_num_free_blocks()
    rejected = create_request(num_tokens=1)
    rejected.kv_transfer_params = dict(
        do_remote_prefill=True,
        transfer_id="rejected-write",
        remote_host="127.0.0.1",
        remote_notify_port=port,
        remote_tp_size=1,
    )
    scheduler.add_request(rejected)
    scheduler.finish_requests(rejected.request_id, RequestStatus.FINISHED_ABORTED)
    assert producer.poll(1000)
    assert msgpack.loads(producer.recv_multipart()[-1]) == {
        "type": "release",
        "transfer_id": "rejected-write",
        "consumer_tp_size": 1,
    }
    assert rejected.request_id not in scheduler.requests
    assert pool.get_num_free_blocks() == free_before
