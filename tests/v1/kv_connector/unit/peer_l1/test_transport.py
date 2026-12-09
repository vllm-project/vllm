# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDMA transport selection, read completion, and grant lifetime."""

import gc
import os
import threading
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial

import msgspec
import pytest
import torch

from tests.v1.kv_connector.unit.peer_l1.utils import (
    make_session,
    wait_until,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import (
    async_load,
    rdma,
    transport,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import (
    CopyJob,
    PeerMemory,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native import NativeOwner
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import (
    ByteRanges,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import PeerL1Config
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    NativeOwnerChannel,
    make_peer_key,
    release_grant,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.transport import (
    PeerReadTransport,
    ReadState,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.transports.mori import (
    Advertisement,
    MoRITransport,
)

pytestmark = pytest.mark.cpu_test
PLUGIN = __name__ + ":FakeTransport"


class Batch:
    def __init__(self):
        self.result = ReadState.PENDING
        self.drain_event = threading.Event()
        self.lock = threading.Lock()

    def state(self):
        return self.result

    def drained(self):
        if not self.lock.acquire(blocking=False):
            return False
        try:
            return self.drain_event.is_set()
        finally:
            self.lock.release()


class FakeTransport(PeerReadTransport):
    name = "fake"
    max_ranges_per_post = 1
    max_range_bytes = 1
    max_bytes_per_post = 1
    max_outstanding_posts = 4
    max_outstanding_bytes = 4
    enabled = True
    mode = ""

    @classmethod
    def available(cls):
        return cls.enabled

    def __init__(self, storage, host, mode=None):
        self.storage = storage
        if mode is not None:
            self.mode = mode
        self.batches: list[Batch] = []
        self.posted = threading.Event()
        self.closed = threading.Event()

    def advertisement(self):
        return b"fake registered memory"

    def open(self, advertisement):
        return self

    @property
    def batch(self):
        return self.batches[0]

    def prepare(self, ranges):
        assert all(0 < size <= self.max_range_bytes for size in ranges.sizes)
        batch = Batch()
        self.batches.append(batch)
        return batch

    def post(self, batch):
        self.posted.set()
        if self.mode == "raise_post":
            raise RuntimeError("partial post")
        if self.mode == "success":
            batch.result = ReadState.SUCCEEDED
            batch.drain_event.set()
        elif self.mode == "failed":
            batch.result = ReadState.FAILED

    def close(self):
        self.closed.set()


def test_transport_selection_rejects_unknown_unavailable_or_ambiguous_plugins(
    monkeypatch,
):
    monkeypatch.setattr(transport, "TRANSPORTS", {"alias": lambda: FakeTransport})
    with pytest.raises(ValueError, match="rdma_transport=.* is unknown"):
        transport.get_transport(PLUGIN)
    monkeypatch.setattr(FakeTransport, "enabled", False)
    with pytest.raises(RuntimeError, match="unavailable"):
        transport.get_transport("alias")
    with pytest.raises(RuntimeError, match="available=\\[\\]"):
        transport.get_transport()
    monkeypatch.setattr(FakeTransport, "enabled", True)
    monkeypatch.setitem(transport.TRANSPORTS, "another", lambda: OtherTransport)
    with pytest.raises(RuntimeError, match="set rdma_transport"):
        transport.get_transport()
    with pytest.raises(ValueError, match="rdma_transport='missing' is unknown"):
        transport.get_transport("missing")


def test_mori_transport_registers_whole_storage_and_reuses_owned_reads(
    monkeypatch, mori_sdk
):
    monkeypatch.delenv("MORI_DISABLE_AUTO_XGMI", raising=False)
    backend = MoRITransport(torch.UntypedStorage(128), "127.0.0.1")
    assert isinstance(backend.wrapper, MoRIIOWrapper)
    assert backend.engine.registered == [backend.tensor]
    assert backend.tensor.numel() == 128
    assert os.environ["MORI_DISABLE_AUTO_XGMI"] == "1"
    advertised = msgspec.json.decode(backend.advertisement(), type=Advertisement)
    assert advertised.version == 1
    session = backend.open(backend.advertisement())
    backend.tensor.copy_(torch.arange(128, dtype=torch.uint8))
    expected = backend.tensor[8:24].clone()
    batch = session.prepare(ByteRanges.from_ranges([(8, 4, 16)]))
    assert batch.state() is ReadState.PENDING
    assert not backend.engine.posted.is_set()
    session.post(batch)
    assert torch.equal(backend.tensor[4:20], expected)
    assert batch.state() is ReadState.SUCCEEDED and batch.drained()
    backend.engine.statuses[0].result = "failed"
    assert batch.state() is ReadState.FAILED and not batch.drained()
    source = MoRITransport(torch.UntypedStorage(32), "127.0.0.1")
    session = backend.open(source.advertisement())
    partial_batch = session.prepare(ByteRanges.from_ranges([(8, 4, 16)]))

    def partial_post(*arguments):
        assert arguments[5][0] is partial_batch.status
        raise RuntimeError("partial native post")

    monkeypatch.setattr(backend.engine, "BatchRead", partial_post)
    with pytest.raises(RuntimeError, match="partial native post"):
        session.post(partial_batch)
    assert partial_batch.arguments[5][0] is partial_batch.status
    assert partial_batch.arguments[2][0] is source.wrapper.local_memory_metadata
    backend.close()
    assert backend.tensor.numel() == 128
    with pytest.raises(ValueError, match="version"):
        backend.open(msgspec.json.encode(replace(advertised, version=2)))
    monkeypatch.setenv("MORI_DISABLE_AUTO_XGMI", "0")
    with pytest.raises(ValueError, match="MORI_DISABLE_AUTO_XGMI=1"):
        MoRITransport(torch.UntypedStorage(128), "127.0.0.1")


class OtherTransport(FakeTransport):
    name = "other"


@dataclass
class Receive:
    owner: NativeOwner
    member: PeerMemory
    credential: bytes
    receives: async_load.AsyncReceives
    job: CopyJob
    now: list[float]

    def start(self, blocks=((0, 1, 17),)):
        return self.receives.add(replace(self.job, blocks=blocks), 1)


@pytest.fixture
def receive(tcp_members, monkeypatch, request):
    owner, member = tcp_members.create(lease_ms=30000)
    if getattr(request, "param", None) == "fake":
        member = replace(member, rdma_transport="fake")
        tcp_members.publish([(owner, member)])
    channel = NativeOwnerChannel(
        member.endpoint, member.epoch, 88, tcp_members.cleanup, lease_s=30
    )
    peer_key = make_peer_key(b"transport")
    owner.publish([peer_key], [1])
    grant = channel.acquire_exact([peer_key])
    assert grant is not None
    now = [grant.acquired_before]
    monkeypatch.setattr(async_load, "monotonic", lambda: now[0])
    receives = async_load.AsyncReceives(partial(release_grant, channel.cleanup))
    job = CopyJob("source", grant, (), "read", member)
    return Receive(owner, member, tcp_members.credential, receives, job, now)


def run_single_post(receive, *, result, expired=False):
    read = receive.start()
    assert receive.owner.absorb()[0] == [1]
    backend = FakeTransport(torch.UntypedStorage(128), "host", result)
    session = make_session(
        backend, receive.member, credential=receive.credential, transport=FakeTransport
    )
    if expired:
        receive.now[0] = read.lease_cutoff
    session.run(read, lambda: True, threading.Event())
    return backend, read


@pytest.mark.parametrize("expired", [False, True])
def test_single_read_releases_source_after_success_or_lease_expiry(receive, expired):
    run_single_post(receive, result="success", expired=expired)
    output = receive.receives.poll()
    assert output.finished_recving == {"read"}
    assert output.failed_recving == ({"read"} if expired else set())
    meta = receive.receives.metadata(0)
    assert not meta.quarantined and not meta.failed_peers
    wait_until(lambda: receive.owner.refs == 0)
    _, free, _, served = receive.owner.absorb()
    assert (free, served) == (([1], []) if expired else ([], [1]))


def test_failed_post_reports_failure_before_drain(receive):
    backend, read = run_single_post(receive, result="failed")
    output = receive.receives.poll()
    assert output.finished_recving == output.failed_recving == {"read"}
    meta = receive.receives.metadata(0)
    assert read.read_id in meta.quarantined and meta.failed_peers == {
        receive.member.endpoint
    }
    assert receive.owner.refs == 1
    backend.batch.result = ReadState.SUCCEEDED
    backend.batch.drain_event.set()
    assert not receive.receives.poll().finished_recving
    assert receive.receives.metadata(0).drained == {read.read_id}
    wait_until(lambda: receive.owner.refs == 0)
    assert receive.owner.absorb() == ([], [1], [], [])


def test_aborted_request_does_not_demote_source_after_post(receive):
    read = receive.start()
    assert receive.owner.absorb()[0] == [1]
    assert read.begin()
    assert not receive.receives.poll({"read"}).finished_recving
    read.complete(True, drained=True)
    receive.receives.poll()
    wait_until(lambda: receive.owner.refs == 0)
    assert receive.owner.absorb() == ([], [1], [], [])


def test_worker_drain_query_does_not_wait_for_a_transport_lock(receive):
    read = receive.start()
    batch = Batch()
    assert read.begin(1)
    read.complete(False, drained=False, drain_query=batch.drained)
    held, release, queried = threading.Event(), threading.Event(), threading.Event()

    def post():
        with batch.lock:
            held.set()
            assert release.wait(10)
            batch.drain_event.set()

    def poll():
        receive.receives.poll()
        queried.set()

    io = threading.Thread(target=post)
    io.start()
    assert held.wait(5)
    worker = threading.Thread(target=poll)
    worker.start()
    try:
        assert queried.wait(5)
        assert receive.receives.metadata(0).quarantined == {read.read_id: (17,)}
    finally:
        release.set()
        io.join(timeout=5)
        worker.join(timeout=5)
    receive.receives.poll()
    assert receive.receives.metadata(0).drained == {read.read_id}


@pytest.mark.parametrize("receive", ["fake"], indirect=True)
def test_close_retains_published_storage_and_unknown_batches(receive, monkeypatch):
    read = receive.start()
    monkeypatch.setattr(transport, "TRANSPORTS", {"fake": lambda: FakeTransport})
    monkeypatch.setattr(FakeTransport, "mode", "raise_post")
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda device: None)
    monkeypatch.setenv("PEER_L1_TEST_SECRET", "transport test secret")
    domain = replace(
        PeerL1Config.from_options(
            {
                "instance_id": "local",
                "shared_secret_env": "PEER_L1_TEST_SECRET",
                "kv_compatibility_id": "weights",
                "control_host": "127.0.0.1",
                "control_port": 29000,
            }
        ),
        credential=receive.credential,
    )
    storage = torch.UntypedStorage(128)
    mover = rdma.RdmaReadMover(
        replace(domain, rdma_transport="fake"),
        storage,
        receive.member,
    )
    mover.submit(read, lambda: True)
    assert isinstance(mover.transport, FakeTransport)
    assert mover.transport.posted.wait(5)
    wait_until(lambda: read.snapshot()[0])
    receive.receives.poll()
    mover.close()
    assert mover.storage is storage
    assert mover.transport.closed.is_set()
    assert read.resources and not read.snapshot()[2]
    # A published registration stays retained even with no reader-side jobs.
    empty = rdma.RdmaReadMover(
        replace(domain, rdma_transport="fake"),
        storage,
        receive.member,
    )
    empty.close()
    held, idle = weakref.ref(mover), weakref.ref(empty)
    del mover, empty
    gc.collect()
    for reference in (held, idle):
        retained = reference()
        assert retained is not None and retained.storage is storage


class PipelineTransport(FakeTransport):
    max_ranges_per_post = 2
    max_outstanding_bytes = 2

    def __init__(self, fail_second_post):
        super().__init__(torch.UntypedStorage(128), "host")
        self.fail_second_post = fail_second_post
        self.posts = []

    def post(self, batch):
        self.posts.append(batch)
        if len(self.posts) == 2 and self.fail_second_post:
            raise RuntimeError("second post partially submitted")

    def finish(self, index):
        batch = self.posts[index]
        batch.result = ReadState.SUCCEEDED
        batch.drain_event.set()


@contextmanager
def running_pipeline(receive, *, near_lease_cutoff=False, fail_second_post=False):
    assert receive.owner.absorb()[0] == [1]
    backend = PipelineTransport(fail_second_post)
    read = receive.start(blocks=((0, 1, 17), (0, 2, 19), (0, 3, 21)))
    session = make_session(
        backend,
        receive.member,
        credential=receive.credential,
        transport=PipelineTransport,
    )
    if near_lease_cutoff:
        receive.now[0] = read.lease_cutoff - 1.5
    stop = threading.Event()
    thread = threading.Thread(target=session.run, args=(read, lambda: True, stop))
    thread.start()
    try:
        wait_until(lambda: len(backend.posts) == 2)
        yield backend, read
        thread.join(timeout=5)
        assert not thread.is_alive()
    finally:
        stop.set()
        thread.join(timeout=5)


def post_third_read(receive, backend):
    receive.now[0] += 0.75
    backend.finish(1)
    wait_until(lambda: len(backend.posts) == 3)


def assert_quarantined(receive, read):
    result = receive.receives.poll()
    assert result.failed_recving == result.finished_recving == {"read"}
    assert receive.owner.refs == 1 and read.resources
    meta = receive.receives.metadata(0)
    assert read.read_id in meta.quarantined
    assert meta.failed_peers == {receive.member.endpoint}


def test_rdma_pipeline_progress_extends_the_read_timeout(receive):
    with running_pipeline(receive) as (backend, _):
        post_third_read(receive, backend)
        receive.now[0] += 0.75
        backend.finish(0)
        backend.finish(2)
    result = receive.receives.poll()
    assert result.finished_recving == {"read"} and not result.failed_recving
    wait_until(lambda: receive.owner.refs == 0)


@pytest.mark.parametrize(
    "near_lease_cutoff", [False, True], ids=["inactivity", "half_lease"]
)
def test_rdma_pipeline_timeout_holds_grant_until_all_posts_drain(
    receive, near_lease_cutoff
):
    with running_pipeline(receive, near_lease_cutoff=near_lease_cutoff) as (
        backend,
        read,
    ):
        post_third_read(receive, backend)
        if near_lease_cutoff:
            assert read.deadline == read.lease_cutoff
            receive.now[0] = read.lease_cutoff
        else:
            receive.now[0] += 1.25
    assert_quarantined(receive, read)
    for i in range(3):
        backend.finish(i)
    assert not receive.receives.poll().finished_recving
    assert receive.receives.metadata(0).drained == {read.read_id}
    wait_until(lambda: receive.owner.refs == 0)
    assert receive.owner.absorb() == ([], [1], [], [])


def test_partially_posted_read_keeps_its_grant_after_known_batches_drain(receive):
    with running_pipeline(receive, fail_second_post=True) as (backend, read):
        pass
    assert_quarantined(receive, read)
    for i in range(2):
        backend.finish(i)
    assert not receive.receives.poll().finished_recving
    assert not receive.receives.metadata(0).drained
    assert receive.owner.refs == 1


@pytest.mark.parametrize("receive", ["fake"], indirect=True)
def test_full_rdma_queue_fails_request_without_endpoint_penalty(receive, monkeypatch):
    read = receive.start()
    entered, unblock = threading.Event(), threading.Event()

    class BlockedTransport(FakeTransport):
        def open(self, advertisement):
            entered.set()
            assert unblock.wait(5)
            return self

    monkeypatch.setitem(transport.TRANSPORTS, "fake", lambda: BlockedTransport)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda device: None)
    mover = rdma.RdmaReadMover(
        PeerL1Config(
            host="127.0.0.1", credential=receive.credential, rdma_transport="fake"
        ),
        torch.UntypedStorage(128),
        receive.member,
    )
    try:
        # The first receive blocks setup and leaves the I/O queue available to fill.
        for index in range(129):
            job = replace(
                read.job,
                request_id=str(index),
                grant=replace(
                    read.job.grant, sequence=read.job.grant.sequence + index + 1
                ),
            )
            mover.submit(receive.receives.add(job, 1), lambda: False)
            if index == 0:
                assert entered.wait(5)
        mover.submit(read, lambda: True)
        assert receive.receives.poll().failed_recving == {"read"}
        assert not receive.receives.metadata(0).failed_peers
        wait_until(lambda: receive.owner.refs == 0)
    finally:
        unblock.set()
        mover.close()


def test_rdma_poll_backoff_grows_to_cap_and_resets_on_completion(receive):
    backend = FakeTransport(torch.UntypedStorage(128), "host")
    read = receive.start(blocks=((0, 1, 17), (0, 2, 19)))

    class PollWait(threading.Event):
        def __init__(self):
            super().__init__()
            self.delays = []

        def wait(self, timeout=None):
            self.delays.append(timeout)
            if len(self.delays) >= 16:
                batch = backend.batches[-1]
                batch.result = ReadState.SUCCEEDED
                batch.drain_event.set()
            return False

    stop = PollWait()

    class ReadLimits(FakeTransport):
        max_outstanding_posts = 1
        max_outstanding_bytes = 1

    session = make_session(
        backend, receive.member, credential=receive.credential, transport=ReadLimits
    )
    session.run(read, lambda: True, stop)
    assert not receive.receives.poll().failed_recving
    *waiting, after_completion = stop.delays
    assert 0 < waiting[0] < waiting[-1]
    assert waiting == sorted(waiting) and waiting[-2] == waiting[-1]
    assert after_completion == waiting[0]
