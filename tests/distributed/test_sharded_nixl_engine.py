# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NIXL transport's own layer: the NIXL agent of a process, the thread
that reads its incoming messages, and one read of a peer's memory; and a
worker's startup on it."""

import ctypes
import dataclasses
import json
import multiprocessing
import queue
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed import nixl_utils
from vllm.distributed.weight_transfer import (
    WeightTransferEngineFactory,
    WeightTransferTrainerFactory,
    sharded_nixl_engine,
)
from vllm.distributed.weight_transfer.sharded_common import WireBucket
from vllm.distributed.weight_transfer.sharded_engine import _Bucket
from vllm.distributed.weight_transfer.sharded_nixl_engine import (
    NIXLConsumerAPI,
    ShardedNIXLWeightTransferEngine,
    ShardedNIXLWeightTransferInitInfo,
    _NIXLAgent,
    _NIXLWorkerServer,
    blob_to_text,
    decode,
    encode,
    text_to_blob,
)
from vllm.distributed.weight_transfer.sharded_nixl_trainer import (
    ShardedNIXLTrainerWeightTransferEngine,
    _NIXLTrainerServer,
)
from vllm.platforms import current_platform

WAIT_S = 20.0


def _bucket(seq: int = 0) -> _Bucket:
    """The whole of `w`: bucket `seq` of trainer rank 0, and of the worker."""
    return _Bucket(0, seq, 0, [("w", ((0, 8),))], nbytes=32, index=seq)


class _Sync:
    NIXL_THREAD_SYNC_STRICT = "strict"


class _Config:
    def __init__(self, backends=None, sync_mode=None):
        self.backends, self.sync_mode = backends, sync_mode


class _Wrapper:
    """A stand-in for NIXL's agent, among agents of one process: a message
    goes to the peer's list, and a read copies the bytes in the process. As
    with NIXL, a blob names the memory pinned when it was made, and a read
    of any other memory of that peer is refused."""

    agents: dict[str, "_Wrapper"] = {}

    def __init__(self, name, config):
        self.name, self.config, self.backend = name, config, None
        self.inbox: list[tuple[str, bytes]] = []
        self.lock = threading.Lock()
        self.pinned: list[torch.Tensor] = []
        self.known: dict[str, list[list[int]]] = {}
        self.polls = 0
        _Wrapper.agents[name] = self

    def create_backend(self, name, params):
        self.backend = name

    def get_agent_metadata(self):
        regions = [[m.data_ptr(), m.numel()] for m in self.pinned]
        return json.dumps([self.name, regions]).encode()

    def add_remote_agent(self, blob):
        name, regions = json.loads(blob)
        self.known[name] = regions
        return name.encode()  # NIXL names a loaded agent in bytes

    def make_connection(self, peer):
        assert isinstance(peer, str) and peer in _Wrapper.agents

    def send_notif(self, peer, message):
        target = _Wrapper.agents[peer]
        with target.lock:
            target.inbox.append((self.name, message))

    def get_new_notifs(self):
        with self.lock:
            got, self.inbox = self.inbox, []
        self.polls += 1
        out: dict[str, list[bytes]] = {}
        for sender, message in got:
            out.setdefault(sender, []).append(message)
        return out

    def get_reg_descs(self, memory):
        return memory

    def register_memory(self, registration):
        self.pinned.append(registration)

    def deregister_memory(self, registration):
        self.pinned = [m for m in self.pinned if m is not registration]

    def get_xfer_descs(self, descs, kind):
        return descs

    def initialize_xfer(self, op, local, remote, peer, release):
        assert op == "READ"
        source, nbytes, _ = remote[0]
        end = source + nbytes
        if not any(a <= source and end <= a + n for a, n in self.known[peer]):
            raise RuntimeError("NIXL_ERR_NOT_FOUND")
        return {"local": local, "remote": remote, "peer": peer, "release": release}

    def transfer(self, handle):
        return "PROC"

    def check_xfer_state(self, handle):
        (address, nbytes, _), (source, _, _) = handle["local"][0], handle["remote"][0]
        ctypes.memmove(address, source, nbytes)
        self.send_notif(handle["peer"], handle["release"])
        return "DONE"

    def release_xfer_handle(self, handle):
        handle["released"] = True


@pytest.fixture
def standin(monkeypatch):
    _Wrapper.agents = {}
    monkeypatch.setattr(nixl_utils, "NixlWrapper", _Wrapper, raising=False)
    monkeypatch.setattr(nixl_utils, "nixl_agent_config", _Config, raising=False)
    monkeypatch.setattr(nixl_utils, "nixl_thread_sync_t", _Sync, raising=False)
    monkeypatch.setattr(nixl_utils, "check_nixl_version", lambda minimum: None)
    made: list[_NIXLAgent] = []

    def make(name, on_message=lambda *message: None):
        made.append(_NIXLAgent(name, on_message))
        return made[-1]

    yield make
    for agent in made:
        agent.close()


def _pair(make, on_a=lambda *m: None, on_b=lambda *m: None):
    a, b = make("a", on_a), make("b", on_b)
    assert a.add_peer(b.blob) == "b" and b.add_peer(a.blob) == "a"
    return a, b


def test_a_message_keeps_its_fields_and_body():
    body = b"line\nbreak\x00\xff"
    assert decode(encode("ready", 3, 0, 41, body=body)) == ("ready", [3, 0, 41], body)
    assert decode(encode("hello")) == ("hello", [], b"")
    # NIXL hands a message over as text on some paths
    assert decode(encode("issue", 7).decode("latin-1")) == ("issue", [7], b"")
    with pytest.raises(ValueError, match="not a message"):
        decode(b"no line end")


def test_messages_arrive_in_order_both_ways(standin):
    got_a: queue.SimpleQueue = queue.SimpleQueue()
    replies: list[_NIXLAgent] = []

    def answer(sender, kind, fields, body):
        # the reader thread itself sends, as a server answers a request
        replies[0].send(sender, "ready", *fields, body=body)

    a, b = _pair(standin, on_a=lambda *m: got_a.put(m), on_b=answer)
    replies.append(b)
    a.set_in_sync(True)
    b.set_in_sync(True)
    for i in range(50):
        a.send("b", "issue", i, body=bytes([i]))
    got = [got_a.get(timeout=WAIT_S) for _ in range(50)]
    assert got == [("b", "ready", [i], bytes([i])) for i in range(50)]


def test_a_sync_wakes_the_reader_from_its_idle_sleep(standin, monkeypatch):
    monkeypatch.setattr(sharded_nixl_engine, "_POLL_IDLE_S", 3600.0)
    got_b: queue.SimpleQueue = queue.SimpleQueue()
    a, b = _pair(standin, on_b=lambda *m: got_b.put(m))
    deadline = time.monotonic() + WAIT_S
    while _Wrapper.agents["b"].polls == 0:  # its first poll, then the long sleep
        assert time.monotonic() < deadline
        time.sleep(0.001)
    a.send("b", "issue", 1)
    with pytest.raises(queue.Empty):
        got_b.get(timeout=0.3)
    b.set_in_sync(True)
    assert got_b.get(timeout=WAIT_S) == ("a", "issue", [1], b"")


def test_a_bad_message_is_skipped_but_a_broken_agent_fails_its_check(
    standin, monkeypatch
):
    got_b: queue.SimpleQueue = queue.SimpleQueue()

    def take(sender, kind, fields, body):
        if kind == "bad":
            raise ValueError("cannot take this")
        got_b.put(kind)

    a, b = _pair(standin, on_b=take)
    b.set_in_sync(True)
    a.send("b", "bad", 1)
    a.send("b", "issue", 1)
    assert got_b.get(timeout=WAIT_S) == "issue" and b._reader.is_alive()

    def broken(self):
        raise RuntimeError("agent is gone")

    monkeypatch.setattr(_Wrapper, "get_new_notifs", broken)
    deadline = time.monotonic() + WAIT_S
    while b._reader.is_alive():
        assert time.monotonic() < deadline
        time.sleep(0.001)
    with pytest.raises(RuntimeError, match="reader thread failed"):
        b.check()
    b.send("a", "abort", 1)  # it can still tell the others


def test_close_stops_the_reader_thread(standin):
    a = standin("a")
    assert a._reader.is_alive()
    a.close()
    assert not a._reader.is_alive()


def _trainer_server(name, **settings):
    """A trainer server with a CPU arena, and its blob."""
    server = _NIXLTrainerServer(
        name=name,
        pull_threads=2,
        served={"w": ("float32", (8,))},
        units={"w": 0},
        arena_bytes=1 << 10,
        bucket_bytes=64,
        stall_timeout_s=WAIT_S,
        **settings,
    )
    return server, server._serve(torch.zeros(1 << 10, dtype=torch.uint8))


@pytest.fixture
def startup(standin, monkeypatch):
    """A trainer server and a worker's transport, each with its own stand-in
    agent; yields them with the worker's init info."""
    monkeypatch.setattr(
        torch.accelerator, "current_device_index", lambda *a, **kw: 0, raising=False
    )
    server, blob = _trainer_server("trainer")
    api = NIXLConsumerAPI(_NIXLWorkerServer())
    yield (
        server,
        api,
        ShardedNIXLWeightTransferInitInfo(trainer_blobs=[blob_to_text(blob)]),
    )
    api.close()
    server.shutdown()


def test_a_worker_registers_its_buckets_and_its_pinned_arena(startup):
    server, api, info = startup
    api.connect(info, 3)
    arena = torch.zeros(64, dtype=torch.uint8)
    api.pin(arena)
    api.register([[[("w", ((0, 8),))]]], None)
    (bucket,) = server._buckets[3]
    assert bucket.pieces == (("w", (slice(0, 8),)),) and bucket.nbytes == 32
    # the blob the registration carried names the worker's receive arena
    (worker,) = _Wrapper.agents["trainer"].known
    assert [arena.data_ptr(), 64] in _Wrapper.agents["trainer"].known[worker]
    api.unpin(arena)
    assert not _Wrapper.agents[worker].pinned


def test_a_refused_registration_raises_on_the_worker(startup):
    server, api, info = startup
    api.connect(info, 0)
    api.pin(torch.zeros(64, dtype=torch.uint8))
    with pytest.raises(ValueError, match="'nope' is not served by this trainer"):
        api.register([[[("nope", ((0, 8),))]]], None)
    assert 0 not in server._buckets
    api.register([[[("w", ((0, 8),))]]], None)  # the server still answers
    assert 0 in server._buckets


def test_a_malformed_registration_is_refused(startup, standin):
    """A registration with no bucket list is answered, not left to stop the
    server's reader thread."""
    server, _, info = startup
    got: queue.SimpleQueue = queue.SimpleQueue()
    worker = standin("worker", lambda *message: got.put(message))
    trainer = worker.add_peer(text_to_blob(info.trainer_blobs[0]))
    body = json.dumps({"blob": blob_to_text(worker.blob)}).encode()
    worker.send(trainer, "register", 5, body=body)
    sender, kind, fields, why = got.get(timeout=WAIT_S)
    assert (sender, kind, fields) == (trainer, "refused", [5])
    assert b"not iterable" in why and 5 not in server._buckets


def test_a_read_that_never_ends_fails_after_the_stall_time(startup, monkeypatch):
    server, api, info = startup
    api.connect(info, 3)
    arena = torch.zeros(64, dtype=torch.uint8)
    api.pin(arena)
    api.register([[[("w", ((0, 8),))]]], None)
    server.begin_sync([3], 0)
    pull = api.issue(_bucket(), 0, arena[:32], None)
    server._publish(0, {"w": torch.arange(8, dtype=torch.float32)})
    assert api.wait([pull]) == [pull]
    api._stall_s = 0.3  # a loaded node may need >0.3s to answer the first pull
    monkeypatch.setattr(_Wrapper, "check_xfer_state", lambda self, handle: "PROC")
    with pytest.raises(RuntimeError, match="stall: 1 read.* of sync 0"):
        api.get([pull], [arena[:32]])


def test_a_pull_lands_in_its_slot_and_its_read_frees_the_block(startup):
    server, api, info = startup
    api.connect(info, 3)
    arena = torch.zeros(64, dtype=torch.uint8)
    api.pin(arena)
    api.register([[[("w", ((0, 8),))]]], None)
    weights = torch.arange(8, dtype=torch.float32)
    server.begin_sync([3], 0)
    target = arena[:32]
    # issued before its unit is gathered: the source answers once it is
    pull = api.issue(_bucket(), 0, target, None)
    server._publish(0, {"w": weights})
    assert api.wait([pull]) == [pull]
    api.get([pull], [target])
    assert torch.equal(target.view(torch.float32), weights)
    # the sync ends only once the read's release freed the bucket's block
    assert server.end_sync() == [0]
    assert not server._holds


def test_a_ready_never_read_does_not_stall_the_next_sync(startup):
    """Sync 0 fails with a served block its worker never reads; sync 1
    reuses that block's offset and must still finish with its own weights."""
    server, api, info = startup
    api.connect(info, 3)
    arena = torch.zeros(64, dtype=torch.uint8)
    api.pin(arena)
    api.register([[[("w", ((0, 8),))]]], None)
    target = arena[:32]
    server.begin_sync([3], 0)
    pull = api.issue(_bucket(), 0, target, None)
    server._publish(0, {"w": torch.zeros(8)})
    assert api.wait([pull]) == [pull]  # ready, never read
    with pytest.raises(RuntimeError, match="never registered"):
        api.wait([api.issue(_bucket(5), 0, arena[32:], None)])
    weights = torch.arange(8, dtype=torch.float32)
    server.begin_sync([3], 1)
    pull = api.issue(_bucket(), 1, target, None)
    server._publish(0, {"w": weights})
    assert api.wait([pull]) == [pull]
    api.get([pull], [target])
    assert torch.equal(target.view(torch.float32), weights)
    assert server.end_sync() == [0] and not server._holds


def test_a_pull_its_source_refuses_fails_on_the_worker(startup):
    server, api, info = startup
    api.connect(info, 3)
    arena = torch.zeros(64, dtype=torch.uint8)
    api.pin(arena)
    api.register([[[("w", ((0, 8),))]]], None)
    pull = api.issue(_bucket(5), 0, arena[:32], None)
    with pytest.raises(
        RuntimeError, match="bucket 5 in sync 0 failed.*never registered"
    ):
        api.wait([pull])


def test_a_trainer_server_that_does_not_answer_fails_the_registration(
    standin,
):
    silent = standin("silent")
    api = NIXLConsumerAPI(_NIXLWorkerServer())
    try:
        info = ShardedNIXLWeightTransferInitInfo(
            trainer_blobs=[blob_to_text(silent.blob)], stall_timeout_s=0.3
        )
        api.connect(info, 0)
        with pytest.raises(RuntimeError, match="1 trainer server.* did not answer"):
            api.register([[]], None)
    finally:
        api.close()


def test_a_source_that_stops_answering_fails_its_reader_after_the_stall_time(
    standin,
):
    """The reader's timer: its pull is out, and its source says nothing for
    the trainer's stall time."""
    silent = standin("silent")
    api = NIXLConsumerAPI(_NIXLWorkerServer())
    try:
        info = ShardedNIXLWeightTransferInitInfo(
            trainer_blobs=[blob_to_text(silent.blob)], stall_timeout_s=0.3
        )
        api.connect(info, 0)
        target = torch.zeros(32, dtype=torch.uint8)
        t0 = time.monotonic()
        pull = api.issue(_bucket(), 0, target, None)
        with pytest.raises(RuntimeError, match="stall.*bucket 0 in sync 0.*silent"):
            api.wait([pull])
        assert time.monotonic() - t0 >= 0.3
    finally:
        api.close()


def test_a_failed_sync_stops_every_trainer_server_at_once(startup):
    """One rank's server is told its sync failed; it tells the other, whose
    waiting rank and waiting pull stop with the reason."""
    first, api, info = startup
    second, blob = _trainer_server("trainer-b")
    try:
        first.meet_servers([blob_to_text(blob)])
        second.meet_servers(info.trainer_blobs)
        first.begin_sync([3], 0)
        second.begin_sync([3], 0)
        # a worker waits on the second server for a unit that never comes
        api.connect(
            ShardedNIXLWeightTransferInitInfo(trainer_blobs=[blob_to_text(blob)]), 3
        )
        arena = torch.zeros(64, dtype=torch.uint8)
        api.pin(arena)
        api.register([[[("w", ((0, 8),))]]], None)
        pull = api.issue(_bucket(), 0, arena[:32], None)
        # the waiting pull must not hold up the exit of a trainer that never
        # calls shutdown()
        deadline = time.monotonic() + WAIT_S
        while not (pulls := [t for t in threading.enumerate() if t.name == "pull"]):
            assert time.monotonic() < deadline
            time.sleep(0.001)
        assert all(t.daemon for t in pulls)
        first.fail_sync("update_weights failed: boom", 0)
        with pytest.raises(RuntimeError, match="boom"):
            second.wait_freed()
        with pytest.raises(RuntimeError, match="failed at its source.*boom"):
            api.wait([pull])
        with pytest.raises(RuntimeError, match="boom"):
            first.wait_freed()
        # the failed sync gets no end_sync, yet both poll at the idle pace
        assert not first._agent._in_sync and not second._agent._in_sync
    finally:
        second.shutdown()


def _two_workers(
    trainer_blob: bytes, stall_timeout_s: float = WAIT_S, first_dies: bool = False
) -> list:
    """The same worker of two deployments, each with its transport, its
    server and its receive arena, registered in turn for re-transmit. With
    `first_dies`, the first one's process is gone before the second starts."""
    info = ShardedNIXLWeightTransferInitInfo(
        trainer_blobs=[blob_to_text(trainer_blob)],
        num_consumers=2,
        workers_per_replica=1,
        num_replicas=2,
        retransmit=True,
        stall_timeout_s=stall_timeout_s,
    )
    wire: list[WireBucket] = [[("w", ((0, 8),))]]
    workers = []
    known = set(_Wrapper.agents)
    for consumer in (0, 1):
        serving = _NIXLWorkerServer()
        serving.stall_timeout_s = stall_timeout_s  # as the shared worker sets it
        api = NIXLConsumerAPI(serving)
        workers.append((api, serving, torch.zeros(64, dtype=torch.uint8)))
        api.connect(info, consumer)
        api.pin(workers[-1][2])
        serving.plan(wire)  # as the shared worker does before it registers
        api.register([wire], wire)
        if first_dies and not consumer:
            (name,) = set(_Wrapper.agents) - known
            del _Wrapper.agents[name]  # nothing reaches its agent any more
    return workers


def _land(
    serving: _NIXLWorkerServer, arena: torch.Tensor, weights: torch.Tensor
) -> None:
    """Open sync 0 with one reader on `serving` and land bucket 0 there."""
    serving.begin_sync(0, 1, 2)
    slot = serving.try_take()
    assert slot is not None
    landed = arena[slot * 32 : slot * 32 + 32]
    landed.view(torch.float32).copy_(weights)
    serving.landed(0, slot, landed)


@pytest.mark.parametrize("reader", [1, 0])
def test_a_worker_pulls_a_bucket_from_the_worker_it_met(startup, reader):
    """Inference re-transmit: two workers of two deployments meet through
    the trainer server. The later one writes to the earlier one and waits
    for no answer; the earlier one reads it when it next polls. Either pulls
    a bucket from the place it landed in on the other, which polls for its
    reader until the read lets that place go."""
    trainer, blob = _trainer_server("trainer-r", workers_per_replica=1, introduce=True)
    workers = []
    try:
        workers = _two_workers(blob)
        # the later knows the earlier, which has not read its message yet
        assert set(workers[1][0]._peers) == {0} and not workers[0][0]._peers
        api, _, arena = workers[reader]
        _, serving, source = workers[1 - reader]
        weights = torch.arange(8, dtype=torch.float32)
        _land(serving, source, weights)
        # its own last bucket has landed: it serves its reader out
        out = threading.Thread(target=serving.serve_out)
        out.start()
        target = arena[:32]
        pull = api.issue(_bucket(), 0, target, 1 - reader)
        assert api.wait([pull]) == [pull]
        api.get([pull], [target])
        assert torch.equal(target.view(torch.float32), weights)
        out.join(WAIT_S)
        assert not out.is_alive() and sorted(serving._free) == [0, 1]
    finally:
        for api, _, _ in workers:
            api.close()
        trainer.shutdown()


def test_a_serving_worker_stops_waiting_for_a_reader_after_the_stall_time(
    startup,
):
    """A reader that never pulls does not hold the worker it would pull
    from: that worker's sync ends, with the place still held."""
    trainer, blob = _trainer_server("trainer-r", workers_per_replica=1, introduce=True)
    workers = []
    try:
        workers = _two_workers(blob, stall_timeout_s=0.3)
        _, serving, source = workers[0]
        _land(serving, source, torch.zeros(8))
        t0 = time.monotonic()
        serving.serve_out()
        assert time.monotonic() - t0 >= 0.3 and len(serving._holds) == 1
    finally:
        for api, _, _ in workers:
            api.close()
        trainer.shutdown()


def test_a_worker_whose_sync_failed_fails_the_pulls_of_its_readers(startup):
    """It reads no pull of a sync it left, so it tells the workers it met: a
    pull that is out fails with its reason, and so does one issued after."""
    trainer, blob = _trainer_server("trainer-r", workers_per_replica=1, introduce=True)
    workers = []
    try:
        workers = _two_workers(blob)
        (reader, _, arena), (failed, _, _) = workers
        pull = reader.issue(_bucket(), 0, arena[:32], 1)
        failed.abort(0, RuntimeError("boom"))
        with pytest.raises(RuntimeError, match="bucket 0 in sync 0 failed.*boom"):
            reader.wait([pull])
        with pytest.raises(RuntimeError, match="bucket 1 in sync 0 failed.*boom"):
            reader.wait([reader.issue(_bucket(1), 0, arena[32:], 1)])
    finally:
        for api, _, _ in workers:
            api.close()
        trainer.shutdown()


def test_a_serving_worker_does_not_wait_for_a_reader_whose_sync_failed(startup):
    """A reader that left the sync lets go of nothing more. The worker it
    pulls from reads that while it serves its readers out, and ends then,
    long before the stall time."""
    trainer, blob = _trainer_server("trainer-r", workers_per_replica=1, introduce=True)
    workers = []
    try:
        workers = _two_workers(blob, stall_timeout_s=10 * WAIT_S)
        (_, serving, source), (reader, _, _) = workers
        _land(serving, source, torch.zeros(8))
        out = threading.Thread(target=serving.serve_out, daemon=True)
        out.start()
        reader.abort(0, RuntimeError("boom"))
        out.join(WAIT_S)
        assert not out.is_alive()
    finally:
        for api, _, _ in workers:
            api.close()
        trainer.shutdown()


def test_a_worker_starts_though_a_worker_it_should_meet_is_gone(startup):
    """A deployment that died keeps its address on the trainer server. A
    worker that registers after it cannot reach it, and starts all the same;
    it has not met the dead one, so it cannot be sent to pull from it."""
    trainer, blob = _trainer_server("trainer-r", workers_per_replica=1, introduce=True)
    workers = []
    try:
        workers = _two_workers(blob, stall_timeout_s=0.3, first_dies=True)
        later, _, arena = workers[1]
        with pytest.raises(RuntimeError, match="consumer 0, which it never met"):
            later.issue(_bucket(), 0, arena[:32], 0)
    finally:
        for api, _, _ in workers:
            api.close()
        trainer.shutdown()


def test_a_pull_from_a_worker_never_met_fails_after_the_stall_time(startup):
    _, api, info = startup
    api.connect(dataclasses.replace(info, stall_timeout_s=0.3), 3)
    with pytest.raises(RuntimeError, match="consumer 7, which it never met"):
        api.issue(_bucket(), 0, torch.zeros(32, dtype=torch.uint8), 7)


def test_the_factory_builds_both_sides_by_name():
    engine = WeightTransferEngineFactory.create_engine(
        WeightTransferConfig(backend="sharded_nixl"),
        SimpleNamespace(parallel_config=SimpleNamespace(), model_config=None),
        torch.device("cpu"),
        torch.nn.Linear(1, 1),
    )
    assert type(engine) is ShardedNIXLWeightTransferEngine
    assert isinstance(engine._api, NIXLConsumerAPI)
    trainer_cls = WeightTransferTrainerFactory._registry["sharded_nixl"]()
    assert trainer_cls is ShardedNIXLTrainerWeightTransferEngine


def _peer_process(conn) -> None:
    """The other process of the test below: it answers a hello, then offers
    pinned GPU memory and reports the release it gets for the read."""
    got: queue.SimpleQueue = queue.SimpleQueue()
    agent = _NIXLAgent("peer", lambda *message: got.put(message))
    memory = torch.full((1 << 20,), 7, dtype=torch.uint8, device="cuda")
    registration = agent.pin(memory)  # before the blob, which names it
    conn.send(agent.blob)
    main = agent.add_peer(conn.recv())
    agent.set_in_sync(True)
    _, _, fields, body = got.get(timeout=60)
    agent.send(main, "hello-back", *fields, body=body[::-1])
    agent.send(main, "ready", memory.data_ptr(), memory.device.index)
    conn.send(got.get(timeout=60)[1:3])
    # more memory, pinned after the first blob: a newer blob names it
    newer = torch.full((1 << 20,), 9, dtype=torch.uint8, device="cuda")
    registration_2 = agent.pin(newer)
    conn.send((agent.blob, newer.data_ptr(), newer.device.index))
    conn.send(got.get(timeout=60)[1:3])
    agent.unpin(registration_2)
    agent.unpin(registration)
    agent.close()


@pytest.mark.skipif(
    not (nixl_utils.is_nixl_available() and current_platform.is_cuda()),
    reason="needs NIXL and a GPU",
)
def test_two_processes_exchange_messages_and_one_reads_the_other():
    """The real thing, with no stand-in: two processes on one node, each
    with its own NIXL agent, send messages both ways, and one reads the
    other's pinned GPU memory with the release attached to the read."""
    ctx = multiprocessing.get_context("spawn")
    here, there = ctx.Pipe()
    child = ctx.Process(target=_peer_process, args=(there,), daemon=True)
    child.start()
    got: queue.SimpleQueue = queue.SimpleQueue()
    agent = _NIXLAgent("main", lambda *message: got.put(message))
    try:
        assert here.poll(120), "the other process did not start"
        peer = agent.add_peer(here.recv())
        here.send(agent.blob)
        agent.set_in_sync(True)

        agent.send(peer, "hello", 1, 2, body=b"abc\n\x00")
        assert got.get(timeout=60) == (peer, "hello-back", [1, 2], b"\x00\ncba")

        sender, kind, (address, device_index), _ = got.get(timeout=60)
        assert (sender, kind) == (peer, "ready")
        target = torch.zeros(1 << 20, dtype=torch.uint8, device="cuda")
        registration = agent.pin(target)
        handle = agent.read(peer, target, address, device_index, encode("release", 5))
        deadline = time.monotonic() + 60
        while not agent.read_done(handle):
            assert time.monotonic() < deadline
            time.sleep(0.0005)
        assert int(target.min()) == 7 and int(target.max()) == 7
        assert here.poll(60), "the other process got no release"
        assert here.recv() == ("release", [5])

        # as after a worker's new plan: the peer's newer blob, loaded over
        # the first, lets this agent read the memory the peer pinned since
        assert here.poll(60), "the other process sent no newer blob"
        blob, address, device_index = here.recv()
        assert agent.add_peer(blob) == peer
        handle = agent.read(peer, target, address, device_index, encode("release", 6))
        deadline = time.monotonic() + 60
        while not agent.read_done(handle):
            assert time.monotonic() < deadline
            time.sleep(0.0005)
        assert int(target.min()) == 9 and int(target.max()) == 9
        assert here.poll(60), "the other process got no second release"
        assert here.recv() == ("release", [6])
        agent.unpin(registration)
    finally:
        agent.close()
        child.join(30)
        if child.is_alive():
            child.kill()
