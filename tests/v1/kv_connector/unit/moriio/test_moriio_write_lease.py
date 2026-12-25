# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""WRITE lease: the prefill renews each transfer on the decode from admission
until its ACK, and the decode fails a renewed receive once the prefill went
silent for 2/3 of `kv_lease_duration`, keeping its blocks. Before the first
renewal, and with a prefill that never renews, `write_recv_timeout` applies."""

import socket
import time
from collections import OrderedDict

import msgpack
import pytest
import zmq

from vllm.distributed.kv_transfer.kv_connector.v1.moriio import (
    moriio_common,
    moriio_connector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    MoRIIOConnectorMetadata,
    MoRIIOConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from ..utils import create_model_runner_output, create_request, create_scheduler
from .test_moriio_connector import _setup_kv_transfer_request
from .test_moriio_connector import create_vllm_config as create_moriio_config
from .test_moriio_write_recv_timeout import BLOCK_SIZE, TIMEOUT_S, TP_SIZE, _Clock
from .test_moriio_write_recv_timeout import _Decode as _TimeoutDecode

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

LEASE_S = moriio_common.MoRIIOConstants.DEFAULT_KV_LEASE_DURATION
EXTENSION_S = LEASE_S * 2 / 3
INTERVAL_S = LEASE_S / 6


@pytest.fixture
def role():
    previous = moriio_common.get_role()
    yield moriio_common.set_role
    moriio_common.set_role(previous)


def _closed_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class _Decode(_TimeoutDecode):
    def step(
        self,
        write_done=frozenset(),
        ranks=range(TP_SIZE),
        saved=None,
        heartbeat=(),
        written=(),
    ):
        """One engine step; TP rank 0 also reports the heartbeats it received
        and the transfers whose writers all reported."""
        out = self.scheduler.schedule()
        scheduled = [self.scheduler.requests[i] for i in out.num_scheduled_tokens]
        outputs = [
            create_model_runner_output(
                scheduled,
                finished_sending=saved,
                finished_recving=set(write_done) if rank in ranks else None,
                kv_connector_worker_meta=(
                    MoRIIOConnectorWorkerMetadata(
                        set(),
                        heartbeat_transfer_ids=set(heartbeat),
                        written_transfer_ids=set(written),
                    )
                    if (heartbeat or written) and rank == 0
                    else None
                ),
            )
            for rank in range(TP_SIZE)
        ]
        return self.scheduler.update_from_output(
            out, self.aggregator.aggregate(outputs)
        )

    def add(self, transfer_id: str, host: str = "127.0.0.1", port: int | None = None):
        """A WRITE receive from the prefill whose first notify port is
        host:port, by default a closed one."""
        port = _closed_port() if port is None else port
        request = create_request(num_tokens=4 * BLOCK_SIZE, do_remote_prefill=True)
        _setup_kv_transfer_request(
            request, remote_host=host, fake_port=port, fake_transfer_id=transfer_id
        )
        self.scheduler.add_request(request)
        self.step()
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        return request

    def steps_until_finished(self, request, max_steps=10):
        for n in range(1, max_steps + 1):
            self.step()
            if request.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
                return n
        return None


@pytest.fixture
def decode(monkeypatch, role):
    role(moriio_common.ROLE.CONSUMER)
    return _Decode(monkeypatch)


def test_busy_prefill_that_renews_completes_past_write_recv_timeout(decode):
    """P slow or queued: renewals keep the receive alive past the fixed
    deadline (#77758 alone fails it at TIMEOUT_S)."""
    request = decode.add("a")
    for _ in range(int(3 * TIMEOUT_S / INTERVAL_S)):
        decode.clock.now += INTERVAL_S
        decode.step(heartbeat={"a"})
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    decode.step({request.request_id})
    decode.step()
    assert request.status == RequestStatus.RUNNING


def test_prefill_gone_silent_fails_after_the_lease_and_holds_blocks(decode):
    """P dead or paused after renewing: the request fails 2/3 of a lease after
    the last renewal, not at TIMEOUT_S, and its blocks wait for the late
    write_done."""
    free_before = decode.pool.get_num_free_blocks()
    request = decode.add("a")
    held = decode.pool.get_num_free_blocks()
    decode.clock.now += INTERVAL_S
    decode.step(heartbeat={"a"})

    decode.clock.now += EXTENSION_S - 1
    decode.step()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    decode.clock.now += 1
    # Seen expired in step 1; step 2 is scheduled after that, and its output
    # (no heartbeat) is in by step 3; then the refused probe.
    steps = decode.steps_until_finished(request)
    assert steps is not None and steps >= 3
    assert request.status == RequestStatus.FINISHED_ERROR
    assert INTERVAL_S + EXTENSION_S < TIMEOUT_S
    decode.step()
    assert decode.pool.get_num_free_blocks() == held

    decode.step({request.request_id})
    assert request.request_id not in decode.scheduler.requests
    assert decode.pool.get_num_free_blocks() == free_before


def test_long_decode_step_does_not_fail_a_renewed_receive(decode):
    """A heartbeat that arrived during a long decode step reaches the
    scheduler after that step's expiry check: it must still count."""
    request = decode.add("a")
    decode.step(heartbeat={"a"})
    decode.clock.now += TIMEOUT_S + EXTENSION_S
    decode.step(heartbeat={"a"})
    for _ in range(3):
        decode.step()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def test_written_receive_waiting_on_another_connector_keeps_write_recv_timeout(
    decode,
):
    """With a range-aware MultiConnector, the receive can still wait for
    another connector after every MoRIIO writer reported, and the prefill no
    longer renews it."""
    request = decode.add("a")
    decode.step(heartbeat={"a"})
    decode.step(written={"a"})
    decode.step(heartbeat={"a"})  # a renewal sent before P saw its ACK
    decode.clock.now += TIMEOUT_S - 1
    decode.step()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    decode.clock.now += 1
    assert decode.steps_until_finished(request) == 3
    assert request.status == RequestStatus.FINISHED_ERROR


def test_renewed_receive_behind_an_unrenewed_one_expires(decode):
    """Renewals break the insertion order of the deadlines: a renewed receive
    queued behind one still on write_recv_timeout must expire on its own."""
    first = decode.add("a")
    decode.clock.now += TIMEOUT_S / 2
    second = decode.add("b")
    decode.step(heartbeat={"b"})
    decode.clock.now += EXTENSION_S + 1
    assert decode.steps_until_finished(second) is not None
    assert second.status == RequestStatus.FINISHED_ERROR
    assert first.status == RequestStatus.WAITING_FOR_REMOTE_KVS


@pytest.fixture
def listening_prefill():
    """A port whose process listens but never accepts: the kernel completes
    connections for it, as for a stopped or busy prefill."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(64)
    yield sock.getsockname()[1]
    sock.close()


def _wait_out_probe(decode, request, steps=50):
    """Steps until the request is no longer waiting, with real time for the
    probe's connect to complete."""
    for _ in range(steps):
        decode.step()
        if request.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
            return
        time.sleep(0.01)


def test_stopped_or_busy_prefill_keeps_its_renewed_receive(decode, listening_prefill):
    """P frozen or in a step longer than the lease: its port still accepts,
    so the receive waits past the lease and completes once P writes."""
    request = decode.add("a", port=listening_prefill)
    decode.step(heartbeat={"a"})
    decode.clock.now += EXTENSION_S + 1
    _wait_out_probe(decode, request)
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    probes = decode.scheduler.connector.connector_scheduler._write_probes
    assert [p.accepted for p in probes.values()] == [True]
    decode.step(heartbeat={"a"})
    decode.step({request.request_id})
    decode.step()
    assert request.status == RequestStatus.RUNNING


def test_accepting_prefill_is_waited_for_at_most_write_recv_timeout(
    decode, listening_prefill
):
    request = decode.add("a", port=listening_prefill)
    held = decode.pool.get_num_free_blocks()
    decode.step(heartbeat={"a"})
    last_heartbeat = decode.clock.now
    while decode.clock.now + EXTENSION_S < last_heartbeat + TIMEOUT_S:
        decode.clock.now += EXTENSION_S
        _wait_out_probe(decode, request)
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    decode.clock.now = last_heartbeat + TIMEOUT_S
    _wait_out_probe(decode, request)
    assert request.status == RequestStatus.FINISHED_ERROR
    decode.step()
    assert decode.pool.get_num_free_blocks() == held


@pytest.mark.parametrize("prefill", ["closed", "unreachable"])
def test_gone_prefill_fails_at_the_lease_and_its_blocks_stay(decode, prefill):
    """A closed port (P exited, or only its listener died) or no answer
    (partition, host down) fails the receive, and its blocks stay allocated:
    neither proves that no write can still land."""
    host, port = ("127.0.0.1", _closed_port())
    if prefill == "unreachable":
        host, port = ("192.0.2.1", 9)  # TEST-NET-1: no answer, or unreachable
    request = decode.add("a", host=host, port=port)
    held = decode.pool.get_num_free_blocks()
    decode.step(heartbeat={"a"})
    decode.clock.now += EXTENSION_S + 1
    for _ in range(50):
        decode.step()
        if request.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
            break
        decode.clock.now += INTERVAL_S / 10
        time.sleep(0.01)
    assert request.status == RequestStatus.FINISHED_ERROR
    for _ in range(3):
        decode.step()
    assert decode.pool.get_num_free_blocks() == held


def test_heartbeat_does_not_revive_a_finished_receive(decode):
    request = decode.add("a")
    connector = decode.scheduler.connector.connector_scheduler
    decode.scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    decode.step(heartbeat={"a", "unknown"})
    assert connector._write_recvs_in_flight[request.request_id] is None
    decode.clock.now += TIMEOUT_S
    decode.step()
    decode.step({request.request_id})
    assert request.request_id not in decode.scheduler.requests


def test_prefill_that_never_renews_keeps_write_recv_timeout(decode):
    """An older prefill: silence longer than the lease is fine until
    TIMEOUT_S."""
    request = decode.add("a")
    decode.clock.now += TIMEOUT_S - 1
    decode.step()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    decode.clock.now += 1
    decode.step()
    assert request.status == RequestStatus.FINISHED_ERROR


def test_written_receive_is_not_extended_by_the_probe(decode, listening_prefill):
    """A receive whose writers reported is on write_recv_timeout: an
    accepting prefill does not keep it waiting past that."""
    request = decode.add("a", port=listening_prefill)
    decode.step(written={"a"})
    decode.clock.now += TIMEOUT_S
    _wait_out_probe(decode, request)
    assert request.status == RequestStatus.FINISHED_ERROR


def test_heartbeat_after_one_rank_wrote_does_not_shorten_the_wait(decode):
    """One decode rank's writers reported before P's first renewal reached
    the scheduler: other ranks may still be written, so a later heartbeat
    must not cut the wait to a lease."""
    free_before = decode.pool.get_num_free_blocks()
    request = decode.add("a")
    held = decode.pool.get_num_free_blocks()
    decode.step(written={"a"}, heartbeat={"a"})
    decode.step(heartbeat={"a"})
    decode.clock.now += EXTENSION_S + 1
    for _ in range(3):
        decode.step()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # P died: no completion, so the receive ends at write_recv_timeout, and
    # the late completion of the other ranks frees its blocks.
    decode.clock.now += TIMEOUT_S
    assert decode.steps_until_finished(request) is not None
    assert request.status == RequestStatus.FINISHED_ERROR
    assert decode.pool.get_num_free_blocks() == held
    decode.step({request.request_id})
    assert decode.pool.get_num_free_blocks() == free_before


def test_decode_advertises_heartbeats_in_its_allocation(decode, monkeypatch):
    connector = decode.scheduler.connector.connector_scheduler
    sent = []

    class _Sock:
        def send(self, data):
            sent.append(msgpack.loads(data))

    monkeypatch.setitem(connector.paths, "tcp://127.0.0.1:4789", _Sock())
    type(connector).send_notify_block(
        connector, "r", "a", [1, 2], host="127.0.0.1", port=4789
    )
    assert sent[0]["kv_lease_duration"] == LEASE_S
    assert sent[0]["heartbeat_port"] == int(connector.side_notify_port)


def test_decode_listener_keeps_heartbeats_and_drops_malformed_ones(role):
    """An older decode's listener stops on this message type, which is why
    the prefill sends it only to decodes that offered heartbeats."""
    role(moriio_common.ROLE.CONSUMER)
    wrapper = MoRIIOWrapper()
    wrapper._handle_message(
        msgpack.dumps({"type": "heartbeat", "transfer_ids": ["a", 3, "b"]})
    )
    wrapper._handle_message(msgpack.dumps({"type": "heartbeat", "transfer_ids": "c"}))
    assert wrapper.pop_heartbeat_transfer_ids() == {"a", "b"}
    assert wrapper.pop_heartbeat_transfer_ids() == set()


@pytest.mark.parametrize(
    "fields, offer",
    [
        ({"heartbeat_port": 7100, "kv_lease_duration": 30.0}, (7100, 30.0)),
        ({}, None),  # an older decode
        ({"heartbeat_port": 7100, "kv_lease_duration": 0}, None),
        ({"heartbeat_port": "7100", "kv_lease_duration": 30.0}, None),
    ],
)
def test_prefill_reads_the_heartbeat_offer(role, fields, offer):
    """Only the rank that sends heartbeats keeps offers."""
    role(moriio_common.ROLE.PRODUCER)
    sender, other = MoRIIOWrapper(), MoRIIOWrapper()
    sender.new_heartbeat_offers = []
    msg = {"type": "remote_blocks", "transfer_id": "a", "block_notify_list": [1]}
    for wrapper in (sender, other):
        wrapper._handle_message(msgpack.dumps(msg | fields))
    assert sender.pop_heartbeat_offers() == ([("a", 0, offer)] if offer else [])
    assert other.new_heartbeat_offers is None


class _Producer:
    def __init__(self, monkeypatch):
        self.clock = _Clock()
        monkeypatch.setattr(moriio_connector, "time", self.clock)
        self.scheduler = create_scheduler(
            create_moriio_config(role="kv_producer", block_size=BLOCK_SIZE)
        )
        self.connector = self.scheduler.connector
        assert isinstance(self.connector, moriio_connector.MoRIIOConnector)
        self.tracker = self.connector.connector_scheduler

    def admit(self, transfer_id: str, **params):
        """A request on the prefill, admitted but not scheduled (queued)."""
        request = create_request(num_tokens=4 * BLOCK_SIZE, do_remote_decode=True)
        _setup_kv_transfer_request(request, fake_transfer_id=transfer_id)
        request.kv_transfer_params.update(params)
        self.connector.on_new_request(request)
        return request

    def meta(self) -> MoRIIOConnectorMetadata:
        meta = self.scheduler.schedule().kv_connector_metadata
        assert isinstance(meta, MoRIIOConnectorMetadata)
        return meta


@pytest.fixture
def producer(monkeypatch, role):
    role(moriio_common.ROLE.PRODUCER)
    return _Producer(monkeypatch)


def test_prefill_renews_a_queued_request_from_admission(producer):
    """Renewed from admission; a queued request does not keep the engine
    stepping by itself (a paused scheduler must be able to go idle)."""
    producer.admit("a")
    producer.admit("b", remote_hosts="10.0.0.2", remote_dp_size_local=2)
    assert producer.meta().heartbeat_start == {
        "a": (["127.0.0.1"], 0),
        "b": (["10.0.0.2"], 2),
    }
    assert not producer.connector.has_pending_push_work()
    meta = producer.meta()
    assert not meta.heartbeat_start and not meta.heartbeat_stop


def test_prefill_stops_renewing_at_its_ack(producer):
    request = producer.admit("a")
    producer.meta()
    producer.connector.update_connector_output(
        KVConnectorOutput(finished_sending={request.request_id})
    )
    assert producer.meta().heartbeat_stop == {"a"}
    assert not producer.connector.has_pending_push_work()


@pytest.mark.parametrize("started", [True, False])
def test_prefill_that_drops_a_request_stops_renewing_it(producer, started):
    """Finished without held blocks (aborted before any write), also before
    its start reached the worker, whose offer for it must go too."""
    request = producer.admit("a")
    if started:
        producer.meta()
    producer.tracker.write_heartbeat_on_finished(request.request_id, delay_free=False)
    meta = producer.meta()
    assert meta.heartbeat_stop == {"a"} and not meta.heartbeat_start


def test_prefill_stops_renewing_a_stuck_transfer(producer):
    """After the request finished, a write that is neither acked nor failed
    within the writer's own bounds is not renewed any longer."""
    request = producer.admit("a")
    producer.meta()
    producer.tracker.write_heartbeat_on_finished(request.request_id, delay_free=True)
    assert producer.connector.has_pending_push_work()
    producer.clock.now += producer.tracker._write_heartbeat_after_finish - 1
    assert not producer.meta().heartbeat_stop
    producer.clock.now += 1
    assert producer.meta().heartbeat_stop == {"a"}


def test_prefill_worker_sends_batched_heartbeats(monkeypatch, role):
    """One message per decode endpoint every lease/6 and newly offered
    transfers at once; nothing to a decode that did not offer, an offer kept
    after this rank's allocation entry is gone, a retired endpoint closed."""
    role(moriio_common.ROLE.PRODUCER)
    clock = _Clock()
    monkeypatch.setattr(moriio_connector, "time", clock)
    ctx = zmq.Context.instance()
    decode = ctx.socket(zmq.ROUTER)
    decode.setsockopt(zmq.LINGER, 0)
    port = decode.bind_to_random_port("tcp://127.0.0.1")
    worker = moriio_connector.MoRIIOConnectorWorker.__new__(
        moriio_connector.MoRIIOConnectorWorker
    )
    worker.moriio_wrapper = MoRIIOWrapper()
    worker.moriio_wrapper.new_heartbeat_offers = []
    worker._write_heartbeats = {}
    worker._write_heartbeat_offers = OrderedDict()
    worker._write_heartbeat_due = {}
    worker._write_heartbeat_socks = {}

    def alloc(transfer_id, offer=True):
        fields = {"heartbeat_port": port, "kv_lease_duration": LEASE_S}
        msg = {"type": "remote_blocks", "transfer_id": transfer_id}
        worker.moriio_wrapper._handle_message(
            msgpack.dumps(msg | {"block_notify_list": [1]} | (fields if offer else {}))
        )

    def send(start=(), stop=()):
        meta = MoRIIOConnectorMetadata()
        meta.heartbeat_start = {t: (["127.0.0.1"], 0) for t in start}
        meta.heartbeat_stop = set(stop)
        worker._send_write_heartbeats(meta)
        received = []
        while decode.poll(500):
            msg = msgpack.loads(decode.recv_multipart()[1])
            received.append(sorted(msg["transfer_ids"]))
        return received

    try:
        alloc("a")
        alloc("old", offer=False)
        assert send(start=["a", "old", "c"]) == [["a"]]
        assert send() == []
        alloc("c")
        worker.moriio_wrapper.done_remote_allocate_req_dict.clear()
        assert send() == [["c"]]
        clock.now += INTERVAL_S
        assert send(stop=["a"]) == [["c"]]
        clock.now += INTERVAL_S
        assert send(stop=["c"]) == []
        assert not worker._write_heartbeat_socks
    finally:
        for sock in worker._write_heartbeat_socks.values():
            sock.close(linger=0)
        decode.close(linger=0)
