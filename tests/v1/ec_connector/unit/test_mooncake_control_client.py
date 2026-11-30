# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ControlClient releases sockets of Consumer addresses that went away."""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import zmq

from vllm.distributed.ec_transfer.ec_connector.mooncake.control import ControlClient

pytestmark = pytest.mark.cpu_test

TIMEOUT_MS = 500


class FakeConsumer:
    """Loopback REP server answering `peers` and counting each request."""

    def __init__(self) -> None:
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.REP)
        self._socket.setsockopt(zmq.LINGER, 0)
        port = self._socket.bind_to_random_port("tcp://127.0.0.1")
        self.addr = f"tcp://127.0.0.1:{port}"
        self.port = port
        self.peers_requests = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            if not self._socket.poll(20):
                continue
            request = self._socket.recv_json()
            if request.get("op") == "peers":
                self.peers_requests += 1
            self._socket.send_json({"ok": True, "result": {"ports": [self.port]}})
        self._socket.close(linger=0)

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        self._context.term()


@pytest.fixture
def consumers():
    created: list[FakeConsumer] = []

    def make(count: int) -> list[FakeConsumer]:
        created.extend(FakeConsumer() for _ in range(count))
        return created[-count:]

    yield make
    for consumer in created:
        if not consumer._stop.is_set():
            consumer.close()


@pytest.fixture
def client():
    created: list[ControlClient] = []

    def make(**kwargs) -> ControlClient:
        created.append(ControlClient(TIMEOUT_MS, **kwargs))
        return created[-1]

    yield make
    for c in created:
        c.close()


def open_fds() -> int:
    return len(os.listdir("/dev/fd"))


def test_cached_address_is_not_rediscovered(consumers, client):
    """A live address keeps its topology and its socket across requests."""
    (consumer,) = consumers(1)
    control = client()

    for _ in range(3):
        assert control.discover_shards(consumer.addr) == [consumer.addr]

    assert consumer.peers_requests == 1


def test_idle_addresses_release_their_sockets(consumers, client):
    """Addresses that stopped receiving requests no longer hold file descriptors."""
    stale, live = consumers(8), consumers(1)[0]
    control = client(idle_ttl_s=0.1)
    for consumer in stale:
        control.discover_shards(consumer.addr)
    grown = open_fds()

    time.sleep(0.2)
    control.discover_shards(live.addr)

    assert open_fds() < grown


def test_address_cap_bounds_file_descriptors(consumers, client):
    """Visiting many addresses keeps at most `max_addresses` of them cached."""
    servers = consumers(12)

    def fds_after_visiting(control: ControlClient) -> int:
        before = open_fds()
        for server in servers:
            control.discover_shards(server.addr)
        return open_fds() - before

    capped = fds_after_visiting(client(max_addresses=2))
    uncapped = fds_after_visiting(client(max_addresses=100))

    assert capped < uncapped / 2


def test_evicted_address_is_rediscovered(consumers, client):
    """Eviction only costs a fresh `peers` request, not a wrong answer."""
    first, second = consumers(2)
    control = client(max_addresses=1)

    control.discover_shards(first.addr)
    control.discover_shards(second.addr)

    assert control.discover_shards(first.addr) == [first.addr]
    assert first.peers_requests == 2


def test_failed_request_discards_socket_and_recovers(consumers, client):
    """A request to a vanished address raises; a later one on a live address works."""
    gone, live = consumers(2)
    control = client()
    assert control.request(gone.addr, {"op": "peers"}) == {"ports": [gone.port]}
    gone.close()

    with pytest.raises(zmq.ZMQError):
        control.request(gone.addr, {"op": "peers"})

    assert control.request(live.addr, {"op": "peers"}) == {"ports": [live.port]}
    assert control.request(live.addr, {"op": "peers"}) == {"ports": [live.port]}


def test_concurrent_requests_do_not_share_a_socket(consumers, client):
    """Threads hitting one address in parallel all get a correct reply."""
    (consumer,) = consumers(1)
    control = client()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _: control.request(consumer.addr, {"op": "peers"}), range(64)
            )
        )

    assert results == [{"ports": [consumer.port]}] * 64


def test_close_releases_every_socket(consumers, client):
    """`close` frees every pooled socket and the context."""
    (consumer,) = consumers(1)
    before = open_fds()
    control = client()
    control.discover_shards(consumer.addr)

    control.close()

    assert open_fds() <= before
