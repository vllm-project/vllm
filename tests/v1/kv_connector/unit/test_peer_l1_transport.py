# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transport plugins preserve ownership independently of failure reporting."""

import os
import threading
from dataclasses import replace
from functools import partial

import pytest
import torch

from tests.v1.kv_connector.unit.peer_l1_utils import (
    clock as clock,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    mori_sdk as mori_sdk,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    tcp_members as tcp_members,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    wait_until,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import (
    async_load,
    rdma,
    transport,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import CopyJob
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import (
    ByteRanges,
    RangePlan,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import (
    Domain,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    NativeOwnerChannel,
    peer_key,
    release_grant,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.stats import PeerL1Stats
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.transport import (
    PeerReadTransport,
    ReadState,
)

pytestmark = pytest.mark.cpu_test
PLUGIN = __name__ + ":FakeTransport"


class Batch:
    def __init__(self):
        self.result = ReadState.PENDING
        self.drained = threading.Event()
        self.lock = threading.Lock()

    def state(self):
        return self.result

    def quiesced(self):
        if not self.lock.acquire(blocking=False):
            return False
        try:
            return self.drained.is_set()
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
            batch.drained.set()
        elif self.mode == "failed":
            batch.result = ReadState.FAILED

    def close(self):
        self.closed.set()


def test_transport_selection_rejects_unknown_unavailable_or_ambiguous_plugins(
    monkeypatch,
):
    monkeypatch.setattr(transport, "TRANSPORTS", {"alias": lambda: FakeTransport})
    with pytest.raises(ValueError, match="Unknown RDMA transport"):
        transport.get_transport(PLUGIN)
    monkeypatch.setattr(FakeTransport, "enabled", False)
    with pytest.raises(RuntimeError, match="unavailable"):
        transport.get_transport("alias")
    with pytest.raises(RuntimeError, match="available=\\[\\]"):
        transport.get_transport()
    monkeypatch.setattr(FakeTransport, "enabled", True)
    monkeypatch.setitem(transport.TRANSPORTS, "another", lambda: OtherTransport)
    with pytest.raises(RuntimeError, match="Set rdma_transport"):
        transport.get_transport()
    with pytest.raises(ValueError, match="Unknown RDMA transport"):
        transport.get_transport("missing")


def test_mori_transport_registers_whole_storage_and_reuses_owned_reads(
    monkeypatch, mori_sdk
):
    import msgspec

    from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
        MoRIIOWrapper,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.transports.mori import (
        Advertisement,
        MoRITransport,
    )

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
    batch = session.prepare(ByteRanges.from_rows([(8, 4, 16)]))
    assert batch.state() is ReadState.PENDING
    assert not backend.engine.posted.is_set()
    session.post(batch)
    assert torch.equal(backend.tensor[4:20], expected)
    assert batch.state() is ReadState.SUCCEEDED and batch.quiesced()
    backend.engine.statuses[0].result = "failed"
    assert batch.state() is ReadState.FAILED and not batch.quiesced()
    source = MoRITransport(torch.UntypedStorage(32), "127.0.0.1")
    session = backend.open(source.advertisement())
    partial_batch = session.prepare(ByteRanges.from_rows([(8, 4, 16)]))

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


@pytest.fixture
def receive(tcp_members, monkeypatch, request):
    owner, member = tcp_members[0](lease_ms=30000)
    if getattr(request, "param", None) == "fake":
        member = replace(member, rdma_transport="fake")
        tcp_members[1]([(owner, member)])
    channel = NativeOwnerChannel(
        member.endpoint, member.epoch, 88, tcp_members[2], lease_s=30
    )
    key = peer_key(b"transport")
    owner.publish([key], [1])
    grant = channel.acquire_exact([key])
    assert grant is not None
    now = [grant.acquired_before]
    monkeypatch.setattr(async_load, "monotonic", lambda: now[0])
    receives = async_load.AsyncReceives(partial(release_grant, channel.cleanup))
    read = receives.add(CopyJob("source", grant, ((0, 1, 17),), "read", member), 1)
    return owner, member, tcp_members[3], receives, read, now


@pytest.mark.parametrize("mode", ["success", "failed", "late", "raise_post", "before"])
def test_generic_executor_keeps_failure_separate_from_quiescence(receive, mode):
    owner, member, credential, receives, read, now = receive
    assert owner.absorb()[0] == [1]
    backend = FakeTransport(torch.UntypedStorage(128), "host", mode)
    session = rdma.RdmaReadSession(
        backend,
        RangePlan.pair(member, member),
        member,
        credential,
        max_ranges_per_post=1,
        max_range_bytes=1,
        max_bytes_per_post=64 << 20,
        max_outstanding_posts=4,
        max_outstanding_bytes=128 << 20,
    )
    if mode == "before":
        now[0] += 16
    thread = threading.Thread(
        target=session.run, args=(read, lambda: True, threading.Event())
    )
    thread.start()
    if mode == "late":
        assert backend.posted.wait(5)
        now[0] += 2
    thread.join(timeout=5)
    assert not thread.is_alive()
    output = receives.poll()
    assert output.finished_recving == {"read"}
    assert output.failed_recving == (set() if mode == "success" else {"read"})
    unsafe = mode in ("failed", "late", "raise_post")
    metadata = receives.metadata(0)
    assert bool(metadata.quarantined) == unsafe
    assert bool(metadata.failed_peers) == unsafe
    if unsafe:
        assert owner.refs == 1
        backend.batch.result = ReadState.SUCCEEDED
        backend.batch.drained.set()
        output = receives.poll()
        assert not output.finished_recving
        assert bool(receives.metadata(0).drained) == (mode != "raise_post")
    if mode != "raise_post":
        wait_until(lambda: owner.refs == 0)
        _, free, _, served = owner.absorb()
        assert (free, served) == (([], [1]) if mode == "success" else ([1], []))
    else:
        assert owner.refs == 1


def test_aborted_request_does_not_demote_source_after_post(receive):
    owner, _, _, receives, read, _ = receive
    assert owner.absorb()[0] == [1]
    assert read.begin()
    assert not receives.poll({"read"}).finished_recving
    read.complete(True, drained=True)
    receives.poll()
    wait_until(lambda: owner.refs == 0)
    assert owner.absorb() == ([], [1], [], [])


def test_worker_drain_query_does_not_wait_for_a_transport_lock(receive):
    _, _, _, receives, read, _ = receive
    batch = Batch()
    assert read.begin(1)
    read.complete(False, drained=False, drain_query=batch.quiesced)
    held, release, queried = threading.Event(), threading.Event(), threading.Event()

    def post():
        with batch.lock:
            held.set()
            assert release.wait(10)
            batch.drained.set()

    def poll():
        receives.poll()
        queried.set()

    io = threading.Thread(target=post)
    io.start()
    assert held.wait(5)
    worker = threading.Thread(target=poll)
    worker.start()
    try:
        assert queried.wait(5)
        assert receives.metadata(0).quarantined == {read.identity: (17,)}
    finally:
        release.set()
        io.join(timeout=5)
        worker.join(timeout=5)
    receives.poll()
    assert receives.metadata(0).drained == {read.identity}


@pytest.mark.parametrize("receive", ["fake"], indirect=True)
def test_close_retains_published_storage_and_unknown_batches(receive, monkeypatch):
    _, member, _, receives, read, _ = receive
    monkeypatch.setattr(transport, "TRANSPORTS", {"fake": lambda: FakeTransport})
    monkeypatch.setattr(FakeTransport, "mode", "raise_post")
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda device: None)
    monkeypatch.setenv("PEER_L1_TEST_SECRET", "transport test secret")
    domain = replace(
        Domain.from_options(
            {
                "instance_id": "local",
                "shared_secret_env": "PEER_L1_TEST_SECRET",
                "kv_compatibility_id": "weights",
                "control_host": "127.0.0.1",
                "control_port": 29000,
            }
        ),
        credential=receive[2],
    )
    storage = torch.UntypedStorage(128)
    mover = rdma.RdmaReadMover(
        replace(domain, rdma_transport="fake"),
        storage,
        member,
        PeerL1Stats(),
    )
    mover.submit(read, lambda: True)
    assert isinstance(mover.transport, FakeTransport)
    assert mover.transport.posted.wait(5)
    wait_until(lambda: read.snapshot()[0])
    receives.poll()
    mover.close()
    assert mover in rdma._PROCESS_LIFETIME
    assert mover.storage is storage
    assert mover.transport.closed.is_set()
    assert read.resources and not read.snapshot()[2]
    # A published registration stays retained even with no reader-side jobs.
    empty = rdma.RdmaReadMover(
        replace(domain, rdma_transport="fake"),
        storage,
        member,
        PeerL1Stats(),
    )
    empty.close()
    assert empty in rdma._PROCESS_LIFETIME and empty.storage is storage


@pytest.mark.parametrize("mode", ["progress", "stall", "half_lease", "partial_post"])
def test_rdma_pipeline_tracks_each_post_and_lease(receive, mode):
    owner, member, credential, receives, original, now = receive

    class Provider(FakeTransport):
        def __init__(self):
            super().__init__(torch.UntypedStorage(128), "host")
            self.post_count = 0

        def post(self, batch):
            self.post_count += 1
            if self.post_count == 2 and mode == "partial_post":
                raise RuntimeError("second post partially submitted")

    backend = Provider()
    receives.reads.pop(original.identity)
    read = receives.add(
        replace(original.job, blocks=((0, 1, 17), (0, 2, 19), (0, 3, 21))), 1
    )
    session = rdma.RdmaReadSession(
        backend,
        RangePlan.pair(member, member),
        member,
        credential,
        max_ranges_per_post=2,
        max_range_bytes=1,
        max_bytes_per_post=1,
        max_outstanding_posts=4,
        max_outstanding_bytes=2,
    )
    if mode == "half_lease":
        now[0] = read.lease_cutoff - 1.5
    stop = threading.Event()
    thread = threading.Thread(target=session.run, args=(read, lambda: True, stop))
    thread.start()

    def finish(index):
        batch = backend.batches[index]
        batch.result = ReadState.SUCCEEDED
        batch.drained.set()

    try:
        wait_until(lambda: backend.post_count == 2)
        assert backend.post_count == 2
        if mode != "partial_post":
            now[0] += 0.75
            finish(1)
            wait_until(lambda: backend.post_count == 3)
            if mode == "progress":
                now[0] += 0.75
                finish(0)
                finish(2)
            elif mode == "half_lease":
                assert read.deadline == read.lease_cutoff
                now[0] = read.lease_cutoff
            else:
                now[0] += 1.25
        thread.join(timeout=5)
        assert not thread.is_alive()
    finally:
        stop.set()
        thread.join(timeout=5)

    output = receives.poll()
    assert output.finished_recving == {"read"}
    assert bool(output.failed_recving) == (mode != "progress")
    if mode == "progress":
        wait_until(lambda: owner.refs == 0)
    else:
        assert owner.refs == 1 and receives.metadata(0).quarantined
        assert read.resources
        for index in range(len(backend.batches)):
            finish(index)
        receives.poll()
        if mode != "partial_post":
            wait_until(lambda: owner.refs == 0)
        else:
            assert owner.refs == 1


@pytest.mark.parametrize("receive", ["fake"], indirect=True)
def test_full_rdma_queue_fails_request_without_endpoint_penalty(receive, monkeypatch):
    owner, member, credential, receives, read, _ = receive
    entered, unblock = threading.Event(), threading.Event()

    class BlockedTransport(FakeTransport):
        def open(self, advertisement):
            entered.set()
            assert unblock.wait(5)
            return self

    monkeypatch.setitem(transport.TRANSPORTS, "fake", lambda: BlockedTransport)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda device: None)
    mover = rdma.RdmaReadMover(
        Domain(host="127.0.0.1", credential=credential, rdma_transport="fake"),
        torch.UntypedStorage(128),
        member,
        PeerL1Stats(),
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
            mover.submit(receives.add(job, 1), lambda: False)
            if index == 0:
                assert entered.wait(5)
        mover.submit(read, lambda: True)
        assert receives.poll().failed_recving == {"read"}
        assert not receives.metadata(0).failed_peers
        wait_until(lambda: owner.refs == 0)
    finally:
        unblock.set()
        mover.close()


def test_rdma_poll_backoff_grows_to_cap_and_resets_on_completion(receive):
    _, member, credential, receives, original, _ = receive
    backend = FakeTransport(torch.UntypedStorage(128), "host")
    receives.reads.pop(original.identity)
    read = receives.add(replace(original.job, blocks=((0, 1, 17), (0, 2, 19))), 1)

    class PollWait(threading.Event):
        def __init__(self):
            super().__init__()
            self.delays = []

        def wait(self, timeout=None):
            self.delays.append(timeout)
            if len(self.delays) >= 6:
                batch = backend.batches[-1]
                batch.result = ReadState.SUCCEEDED
                batch.drained.set()
            return False

    stop = PollWait()
    session = rdma.RdmaReadSession(
        backend,
        RangePlan.pair(member, member),
        member,
        credential,
        max_ranges_per_post=1,
        max_range_bytes=1,
        max_bytes_per_post=1,
        max_outstanding_posts=1,
        max_outstanding_bytes=1,
    )
    session.run(read, lambda: True, stop)
    assert not receives.poll().failed_recving
    assert stop.delays == pytest.approx(
        [0.00005, 0.0001, 0.0002, 0.0004, 0.0008, 0.001, 0.00005]
    )
