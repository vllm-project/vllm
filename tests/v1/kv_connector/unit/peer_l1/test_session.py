# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import msgspec
import pytest
import zmq

from tests.v1.kv_connector.unit.peer_l1.utils import wait_until
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import session
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    Acquire,
    Busy,
    Granted,
    Header,
    Missed,
    OwnerServer,
    Queued,
    ReaderChannel,
    Rejected,
    Release,
    ipc_endpoint,
)

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("close_before_ack", [False, True])
def test_replies_match_sequence_and_epoch_and_cleanup_retries(close_before_ack):
    endpoint = ipc_endpoint()
    wake = Event()
    with ExitStack() as stack:
        router = stack.enter_context(zmq.Context.instance().socket(zmq.ROUTER))
        router.bind(endpoint)
        channel = ReaderChannel(endpoint, 17, ("reader", 0, 2), bytes(32), wake.set)
        stack.callback(channel.close)
        one, two = [channel.acquire([(b"k", 0)]) for _ in range(2)]
        assert one is not None and two is not None

        def receive():
            assert router.poll(2000)
            route, head, body = router.recv_multipart()
            header = msgspec.msgpack.decode(head, type=Header)
            return route, header.sequence, body

        route, seq, _ = receive()
        assert seq == one and receive()[1] == two

        def reply(msg):
            router.send_multipart([route, msgspec.msgpack.encode(msg)])

        reply(Granted(18, one, (9,)))
        reply(Missed(17, two))

        def collected():
            channel.drain()
            return channel.collect(two) == Missed(17, two)

        wait_until(collected)
        assert channel.collect(one) is None
        channel.cleanup(one)
        first = receive()
        assert first[1:] == (one, msgspec.msgpack.encode(Release()))
        reply(Granted(17, one, (4,)))
        reply(Queued(18, one))
        assert wake.wait(2) and channel.retry_due()
        channel.drain()
        assert receive() == first
        if close_before_ack:
            channel.close()
            assert receive() == first
            return
        reply(Queued(17, one))
        # Only the matching acknowledgment makes the slot available again.
        for _ in range(63):
            assert channel.acquire([(b"k", 0)]) is not None
        assert channel.acquire([(b"k", 0)]) is None

        def available():
            channel.drain()
            return channel.acquire([(b"k", 0)]) is not None

        wait_until(available)


def test_owner_authenticates_and_bounds_acquires_and_cleanups():
    endpoint = ipc_endpoint()
    wake = Event()
    with ExitStack() as stack:
        server = OwnerServer(endpoint, 5, bytes(32))
        stack.callback(server.close)
        server.wakeup = wake.set
        dealer = stack.enter_context(zmq.Context.instance().socket(zmq.DEALER))
        dealer.connect(endpoint)

        def send(seq, body, epoch=5, credential=bytes(32)):
            dealer.send_multipart(
                [
                    msgspec.msgpack.encode(
                        Header(credential, ("reader", 0, 1), epoch, seq)
                    ),
                    msgspec.msgpack.encode(body),
                ]
            )

        def response(kind):
            assert dealer.poll(2000)
            return msgspec.msgpack.decode(dealer.recv(), type=kind)

        send(1, Acquire([(b"k", 0)]), credential=b"other")
        assert response(Rejected).reason == "credential"
        send(2, Release(), epoch=3)
        assert response(Rejected) == Rejected(5, 2, "epoch", 3)
        send(3, Acquire([(b"k", 0)] * 65537))
        assert response(Rejected).sequence == 3
        assert not server.pending()
        for seq in range(65):
            send(seq, Acquire([(b"k", 0)]))
        assert response(Busy).sequence == 64
        assert wake.wait(2)
        send(64, Release())
        send(64, Release())
        assert response(Queued) == response(Queued) == Queued(5, 64)
        batch = list(server.batch())
        assert len(batch) == 64
        route, header, _ = batch[0]
        server.reply(route, Granted(5, header.sequence, (4,)))
        assert response(Granted) == Granted(5, 0, (4,))
        for seq in range(63):
            send(seq, Release())
            assert response(Queued).sequence == seq
        send(65, Release())
        send(64, Release())  # A queued duplicate still gets an acknowledgment.
        assert response(Queued).sequence == 64
        assert len(list(server.batch())) == 64
        send(65, Release())
        assert response(Queued).sequence == 65


def test_reader_refuses_public_ipc_directory():
    with TemporaryDirectory(dir="/tmp") as directory:
        Path(directory).chmod(0o755)
        with pytest.raises(ValueError, match="0700"):
            ReaderChannel(
                f"ipc://{directory}/owner", 1, ("reader", 0, 2), bytes(32), lambda: None
            )


def test_replacement_owner_retires_unacknowledged_cleanup():
    endpoint = ipc_endpoint()
    with ExitStack() as stack:
        server = OwnerServer(endpoint, 2, bytes(32))
        stack.callback(server.close)
        channel = ReaderChannel(endpoint, 1, ("reader", 0, 3), bytes(32), lambda: None)
        stack.callback(channel.close)
        seq = channel.acquire([(b"key", 0)])
        assert seq is not None
        channel.cleanup(seq)

        def retired():
            channel.drain()
            return channel.retired

        wait_until(retired)
        assert not channel.retry_due() and not server.pending()
        assert channel.acquire([(b"key", 0)]) is None


def test_leased_cleanup_stops_at_expiry(clock, monkeypatch):
    monkeypatch.setattr(session, "monotonic", clock)
    wake = Event()
    with ExitStack() as stack:
        router = stack.enter_context(zmq.Context.instance().socket(zmq.ROUTER))
        port = router.bind_to_random_port("tcp://127.0.0.1")
        ch = ReaderChannel(
            f"tcp://127.0.0.1:{port}",
            1,
            ("reader", 0, 1),
            bytes(32),
            wake.set,
            lease_s=30,
        )
        stack.callback(ch.close)
        seq = ch.acquire([(b"k", 0)])
        ch.cleanup(seq)
        for _ in range(2):
            assert router.poll(2000)
            router.recv_multipart()
        clock.advance(30)
        assert wake.wait(2) and ch.retry_due()
        ch.drain()
        assert not ch.active() and not ch.retry_due()
        assert not router.poll(0)
