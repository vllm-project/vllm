# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for vllm.v1.kv_offload.tiering.p2p.control.zmq."""

from __future__ import annotations

import collections
import errno
import select
import socket
import time

import msgspec
import pytest
import zmq
from zmq.utils.monitor import recv_monitor_message

from vllm.v1.kv_offload.tiering.p2p.control import zmq as zmq_module
from vllm.v1.kv_offload.tiering.p2p.control.zmq import (
    ZmqConnection,
    ZmqTransport,
    _Sockets,
)

# Transports whose libzmq I/O thread is blocked. Terminating their context
# blocks forever, and garbage collection would terminate it, so they stay
# referenced until the interpreter exits (pyzmq skips the term at exit).
_WEDGED_TRANSPORTS: list[ZmqTransport] = []


def _free_port() -> int:
    """Find a free TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_bind_failure_releases_zmq_context(monkeypatch):
    contexts = []
    context_type = zmq.Context

    def create_context():
        context = context_type()
        contexts.append(context)
        return context

    monkeypatch.setattr(zmq, "Context", create_context)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        try:
            with pytest.raises(zmq.ZMQError) as exc_info:
                ZmqTransport("failed", "127.0.0.1", port)
            assert exc_info.value.errno == zmq.EADDRINUSE
            assert contexts and all(context.closed for context in contexts)
        finally:
            for context in contexts:
                context.destroy(linger=0)


def _make_transport(host: str = "127.0.0.1", attempts: int = 8):
    """Construct a ZmqTransport on a fresh port, retrying on bind collisions.

    Why: _free_port() releases the probe socket before ZmqTransport binds the
    same port — a parallel test run can steal it in between. Retrying on
    ZMQError/OSError closes that race without a production change.
    """
    last_err: Exception | None = None
    for _ in range(attempts):
        port = _free_port()
        try:
            return ZmqTransport(f"{host}:{port}", host, port), port
        except (zmq.ZMQError, OSError) as e:
            last_err = e
    assert last_err is not None
    raise last_err


def _wait_for_inbound(transport: ZmqTransport, deadline: float = 2.0):
    """Poll until at least one new inbound connection is accepted, or fail."""
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        new = transport.poll()
        if new:
            return new
        time.sleep(0.005)
    raise AssertionError(f"no inbound connection within {deadline}s")


def _wait_for_messages(
    transport: ZmqTransport,
    conn: ZmqConnection,
    n: int,
    deadline: float = 2.0,
) -> list[dict]:
    """Poll until `conn` has received at least `n` messages, then return them."""
    end = time.monotonic() + deadline
    msgs: list[dict] = []
    while time.monotonic() < end:
        transport.poll()
        msgs.extend(conn.recv())
        if len(msgs) >= n:
            return msgs
        time.sleep(0.005)
    raise AssertionError(f"got {len(msgs)}/{n} messages within {deadline}s")


def _wait_for_router_event(monitor: zmq.Socket, event: int, deadline: float = 10.0):
    """Consume ROUTER monitor events until `event`, skipping unrelated ones."""
    end = time.monotonic() + deadline
    while (left := end - time.monotonic()) > 0:
        if monitor.poll(int(left * 1000)) and (
            recv_monitor_message(monitor)["event"] == event
        ):
            return
    raise AssertionError(f"no ROUTER monitor event {event:#x} within {deadline}s")


def _fake_peer(ctx: zmq.Context, port: int):
    """A fake peer of the transport on `port`: its id, a DEALER factory, and
    its listener.

    The caller keeps the listener open: the transport dials back every
    inbound peer, and a refused dial kills the connection.
    """
    listener = ctx.socket(zmq.ROUTER)
    peer_id = f"127.0.0.1:{listener.bind_to_random_port('tcp://127.0.0.1')}"

    def dealer(incarnation: int, seq: int = 0) -> zmq.Socket:
        sock = ctx.socket(zmq.DEALER)
        sock.identity = f"{peer_id}#{incarnation}.{seq}".encode()
        # Queued messages must not keep ctx.destroy() waiting once B closes.
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://127.0.0.1:{port}")
        return sock

    return peer_id, dealer, listener


def _send(sock: zmq.Socket, n: int) -> None:
    sock.send(msgspec.msgpack.encode({"n": n}))


def _make_mock_connection(peer_id: str = "test:1234") -> ZmqConnection:
    """Create a ZmqConnection with mock sockets for unit testing."""
    from unittest.mock import MagicMock

    sockets = _Sockets(dealer=MagicMock(), monitor=MagicMock(), router=MagicMock())
    return ZmqConnection(peer_id, sockets)


class TestZmqConnection:
    """Tests for ZmqConnection in isolation (no real sockets)."""

    def test_enqueue_and_recv(self):
        """Messages enqueued are returned by recv() in order."""
        conn = _make_mock_connection()

        conn.enqueue({"type": "a"})
        conn.enqueue({"type": "b"})

        msgs = conn.recv()
        assert list(msgs) == [{"type": "a"}, {"type": "b"}]
        # Second recv is empty
        assert not conn.recv()

    def test_recv_returns_empty_initially(self):
        conn = _make_mock_connection()
        assert not conn.recv()

    def test_alive_initially_true(self):
        conn = _make_mock_connection()
        assert conn.alive is True

    def test_mark_dead(self):
        conn = _make_mock_connection()
        conn.mark_dead()
        assert conn.alive is False

    def test_send_raises_when_closed(self):
        conn = _make_mock_connection()
        conn.mark_dead()

        with pytest.raises(RuntimeError, match="closed connection"):
            conn.send({"type": "test"})


class TestZmqTransportConnectivity:
    """Integration tests for ZmqTransport with real ZMQ sockets."""

    def test_connect_and_send_message(self):
        """Two transports can connect and exchange messages."""
        transport_a, port_a = _make_transport()
        transport_b, port_b = _make_transport()

        try:
            peer_a_id = f"127.0.0.1:{port_a}"
            conn_b_to_a = transport_b.connect(peer_a_id)
            conn_b_to_a.send({"type": "hello", "data": 42})

            new_conns = _wait_for_inbound(transport_a)
            assert len(new_conns) == 1

            conn_a_from_b = new_conns[0]
            assert conn_a_from_b.peer_id == f"127.0.0.1:{port_b}"

            msgs = _wait_for_messages(transport_a, conn_a_from_b, 1)
            assert msgs == [{"type": "hello", "data": 42}]
        finally:
            transport_a.close()
            transport_b.close()

    def test_bidirectional_messaging(self):
        """Both sides can send and receive after connection."""
        transport_a, port_a = _make_transport()
        transport_b, _ = _make_transport()

        try:
            conn_b = transport_b.connect(f"127.0.0.1:{port_a}")
            conn_b.send({"type": "connect", "from": "b"})

            new_conns = _wait_for_inbound(transport_a)
            assert len(new_conns) == 1
            conn_a = new_conns[0]

            conn_a.send({"type": "reply", "from": "a"})

            msgs = _wait_for_messages(transport_b, conn_b, 1)
            assert msgs == [{"type": "reply", "from": "a"}]
        finally:
            transport_a.close()
            transport_b.close()

    def test_poll_returns_empty_when_no_connections(self):
        transport, _ = _make_transport()
        try:
            assert not transport.poll()
        finally:
            transport.close()

    def test_multiple_messages(self):
        """Multiple messages are buffered and returned together."""
        transport_a, port_a = _make_transport()
        transport_b, _ = _make_transport()

        try:
            conn_b = transport_b.connect(f"127.0.0.1:{port_a}")
            conn_b.send({"seq": 1})
            conn_b.send({"seq": 2})
            conn_b.send({"seq": 3})

            new_conns = _wait_for_inbound(transport_a)
            assert len(new_conns) == 1
            conn_a = new_conns[0]

            msgs = _wait_for_messages(transport_a, conn_a, 3)
            assert [m["seq"] for m in msgs] == [1, 2, 3]
        finally:
            transport_a.close()
            transport_b.close()

    def test_duplicate_connect_asserts(self):
        """Connecting to the same peer twice raises AssertionError."""
        # port_a is never bound — we just need a syntactically-valid peer id.
        port_a = _free_port()
        transport_b, _ = _make_transport()
        try:
            transport_b.connect(f"127.0.0.1:{port_a}")
            with pytest.raises(AssertionError, match="already exists"):
                transport_b.connect(f"127.0.0.1:{port_a}")
        finally:
            transport_b.close()

    def test_dead_connection_removed_on_poll(self):
        """Dead connections are cleaned up during poll."""
        transport_a, port_a = _make_transport()
        transport_b, _ = _make_transport()

        try:
            conn_b = transport_b.connect(f"127.0.0.1:{port_a}")
            conn_b.send({"type": "hello"})

            new_conns = _wait_for_inbound(transport_a)
            assert len(new_conns) == 1

            # Mark the inbound connection dead manually.
            new_conns[0].mark_dead()

            # Pruning is synchronous within poll().
            transport_a.poll()
            assert len(transport_a._connections) == 0
            assert new_conns[0]._sockets.dealer.closed
        finally:
            transport_a.close()
            transport_b.close()

    def test_close_is_idempotent(self):
        """Calling close() twice doesn't raise."""
        transport, _ = _make_transport()
        transport.close()
        transport.close()  # should not raise

    def test_send_raises_instead_of_blocking_when_queue_full(self, monkeypatch):
        """A peer that never reads fills the queue; send() raises, not blocks."""
        monkeypatch.setattr(zmq_module, "_SNDHWM", 2)
        transport, _ = _make_transport()
        try:
            # Nothing listens on this port, so queued messages never drain.
            conn = transport.connect(f"127.0.0.1:{_free_port()}")
            start = time.monotonic()
            with pytest.raises(ConnectionError, match="send queue"):
                for _ in range(10):
                    conn.send({"type": "test"})
            assert time.monotonic() - start < 1.0
        finally:
            transport.close()

    def test_poll_partial_inbound_failure_does_not_wedge_subsequent_polls(
        self, monkeypatch
    ):
        """A ZMQError while accepting one inbound peer must not orphan earlier
        accepted peers, wedge subsequent polls, or drop later peers in the batch."""
        client_ctx = zmq.Context()
        transport, port, proxy = _make_fault_transport(monkeypatch)

        peer_a, dealer_a, listener_a = _fake_peer(client_ctx, port)
        peer_b, dealer_b, listener_b = _fake_peer(client_ctx, port)
        peer_c, dealer_c, listener_c = _fake_peer(client_ctx, port)
        dealer_by_peer = {peer_a: dealer_a, peer_b: dealer_b, peer_c: dealer_c}
        seq_by_peer = {peer_a: 1, peer_b: 2, peer_c: 3}
        try:
            sock_a = dealer_a(1, 0)
            sock_b = dealer_b(1, 0)
            sock_c = dealer_c(1, 0)
            _send(sock_a, 1)
            _send(sock_b, 2)
            _send(sock_c, 3)
            proxy.stage_router_frames(3)

            # Peer 1 uses DEALER + PAIR (2 sockets); fail peer 2's DEALER (#3).
            proxy.fail_on_socket_call(3, zmq.ZMQError(errno.EMFILE))
            accepted = transport.poll()
            proxy.clear_fault()

            accepted_ids = {c.peer_id for c in accepted}
            assert len(accepted) == 2
            assert accepted_ids < {peer_a, peer_b, peer_c}
            for conn in accepted:
                assert list(conn.recv()) == [{"n": seq_by_peer[conn.peer_id]}]

            # Subsequent polls stay healthy instead of raising AssertionError.
            assert list(transport.poll()) == []

            # The failed peer can reconnect once resources recover.
            failed_peer = ({peer_a, peer_b, peer_c} - accepted_ids).pop()
            sock_retry = dealer_by_peer[failed_peer](1, 1)
            _send(sock_retry, 4)
            reconnected = _wait_for_inbound(transport)
            assert [c.peer_id for c in reconnected] == [failed_peer]
            assert _wait_for_messages(transport, reconnected[0], 1) == [{"n": 4}]
            _ = (listener_a, listener_b, listener_c)
        finally:
            transport.close()
            client_ctx.destroy(linger=0)

    @pytest.mark.parametrize("fail_at", ["pair_socket", "dealer_connect"])
    def test_open_connection_closes_sockets_on_setup_failure(
        self, monkeypatch, fail_at
    ):
        """A setup error inside connect() closes any sockets already created
        and leaves the peer unconnected so a later retry succeeds."""
        transport, _, proxy = _make_fault_transport(monkeypatch)
        expected_errno = errno.EMFILE if fail_at == "pair_socket" else errno.EINVAL
        try:
            proxy.fail_next_connect(fail_at, zmq.ZMQError(expected_errno), monkeypatch)
            with pytest.raises(zmq.ZMQError) as exc_info:
                transport.connect("127.0.0.1:1")
            proxy.clear_fault()

            assert exc_info.value.errno == expected_errno
            assert len(proxy.dealers) == 1
            assert proxy.dealers[0].closed
            if fail_at == "dealer_connect":
                assert len(proxy.monitors) == 1
                assert proxy.monitors[0].closed

            # Public API check: a subsequent connect does not hit a duplicate entry.
            conn = transport.connect("127.0.0.1:1")
            assert conn.alive
        finally:
            transport.close()


def _make_fault_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ZmqTransport, int, _FaultInjectingContext]:
    real_context = zmq.Context
    proxies: list[_FaultInjectingContext] = []

    def make_ctx() -> _FaultInjectingContext:
        proxies.append(_FaultInjectingContext(real_context))
        return proxies[-1]

    with monkeypatch.context() as m:
        m.setattr(zmq, "Context", make_ctx)
        transport, port = _make_transport()
    return transport, port, proxies[-1]


class _StagedRouterSocket:
    """Wraps a real ROUTER socket so tests can stage N frames before poll()."""

    def __init__(self, sock: zmq.Socket) -> None:
        self._sock = sock
        self._staged: collections.deque[list[bytes]] = collections.deque()

    def stage_frames(self, count: int, deadline: float = 2.0) -> None:
        poller = zmq.Poller()
        poller.register(self._sock, zmq.POLLIN)
        end = time.monotonic() + deadline
        while len(self._staged) < count and time.monotonic() < end:
            if poller.poll(50):
                while len(self._staged) < count:
                    try:
                        self._staged.append(self._sock.recv_multipart(zmq.NOBLOCK))
                    except zmq.Again:
                        break
        assert len(self._staged) == count

    def recv_multipart(self, flags: int = 0):
        if self._staged:
            return self._staged.popleft()
        return self._sock.recv_multipart(flags)

    def __getattr__(self, name: str):
        return getattr(self._sock, name)


class _FaultInjectingContext:
    """Wraps a real zmq.Context for external-boundary fault injection."""

    def __init__(self, context_cls: type[zmq.Context]) -> None:
        self._ctx = context_cls()
        self._router: _StagedRouterSocket | None = None
        self.dealers: list[zmq.Socket] = []
        self.monitors: list[zmq.Socket] = []
        self._socket_calls = 0
        self._fail_call: tuple[int, zmq.ZMQError] | None = None
        self._connect_fault: tuple[str, zmq.ZMQError, pytest.MonkeyPatch] | None = None

    def stage_router_frames(self, count: int) -> None:
        assert self._router is not None
        self._router.stage_frames(count)

    def fail_on_socket_call(self, call_num: int, err: zmq.ZMQError) -> None:
        self._socket_calls = 0
        self._fail_call = (call_num, err)

    def fail_next_connect(
        self, fail_at: str, err: zmq.ZMQError, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._connect_fault = (fail_at, err, monkeypatch)

    def clear_fault(self) -> None:
        self._fail_call = None
        self._connect_fault = None

    def socket(self, sock_type: int):
        if sock_type == zmq.ROUTER:
            self._router = _StagedRouterSocket(self._ctx.socket(sock_type))
            return self._router
        if self._fail_call is not None:
            self._socket_calls += 1
            if self._socket_calls == self._fail_call[0]:
                raise self._fail_call[1]
        if self._connect_fault is not None:
            fail_at, err, _ = self._connect_fault
            if fail_at == "pair_socket" and sock_type == zmq.PAIR:
                raise err
        sock = self._ctx.socket(sock_type)
        if sock_type == zmq.DEALER:
            self.dealers.append(sock)
            if self._connect_fault is not None:
                fail_at, err, monkeypatch = self._connect_fault
                if fail_at == "dealer_connect":
                    monkeypatch.setattr(
                        sock, "connect", lambda _addr: (_ for _ in ()).throw(err)
                    )
        elif sock_type == zmq.PAIR:
            self.monitors.append(sock)
        return sock

    def __getattr__(self, name: str):
        return getattr(self._ctx, name)


class TestZmqReconnect:
    """Reconnecting to a peer whose connection died (real ZMQ sockets).

    A session marks its connection dead while handling messages, which happens
    after the transport's own sweep has run for that tick — so a dead
    connection stays registered until the next poll(). Reconnecting in that
    window must succeed, and the retired connection must release its sockets.
    Real sockets are required: a mock reports every attribute as closed.
    """

    def test_close_after_mark_dead_releases_sockets(self):
        """close() releases sockets even when mark_dead() ran first.

        mark_dead() must not set the flag close() guards on, or every peer
        disconnect leaks a DEALER and a monitor socket.
        """
        transport, _ = _make_transport()
        try:
            conn = transport.connect(f"127.0.0.1:{_free_port()}")
            dealer, monitor = conn._sockets.dealer, conn._sockets.monitor

            conn.mark_dead()
            assert not conn.alive
            assert not dealer.closed

            conn.close()
            assert dealer.closed
            assert monitor.closed
        finally:
            transport.close()

    def test_connect_retires_dead_connection(self):
        """connect() replaces a registered-but-dead connection."""
        transport, _ = _make_transport()
        try:
            # The peer port is never bound — only the peer id matters here.
            peer_id = f"127.0.0.1:{_free_port()}"
            dead = transport.connect(peer_id)
            dead.mark_dead()

            conn = transport.connect(peer_id)

            assert conn is not dead
            assert conn.alive
            assert transport._connections[peer_id] is conn
            assert dead._sockets.dealer.closed
        finally:
            transport.close()

    def test_repeated_reconnect_to_same_peer(self):
        """A flapping peer stays reconnectable.

        Monitor endpoints are inproc addresses that libzmq releases
        asynchronously, so deriving one from peer_id alone makes each
        reconnect race the previous teardown and fail with EADDRINUSE.
        """
        transport, _ = _make_transport()
        try:
            peer_id = f"127.0.0.1:{_free_port()}"
            for _ in range(10):
                conn = transport.connect(peer_id)
                conn.mark_dead()
                transport.poll()
                assert conn._sockets.dealer.closed

            assert not transport._connections
        finally:
            transport.close()

    def test_inbound_message_survives_dead_registration(self):
        """A reconnecting peer's first message is not dropped.

        The receiver's session killed its connection, which stays registered
        until the next sweep. The reconnect's message must open a new
        connection, not go into the dead one and be discarded with it: a
        session announces itself only once.
        """
        transport_a, port_a = _make_transport()
        transport_b, _ = _make_transport()

        try:
            conn_b = transport_b.connect(f"127.0.0.1:{port_a}")
            conn_b.send({"type": "connect", "seq": 1})

            inbound = _wait_for_inbound(transport_a)[0]
            _wait_for_messages(transport_a, inbound, 1)

            inbound.mark_dead()
            conn_b.mark_dead()
            transport_b.poll()
            conn_b = transport_b.connect(f"127.0.0.1:{port_a}")
            conn_b.send({"type": "connect", "seq": 2})

            # Wait until the frame is readable on the ROUTER, so the message is
            # known to have arrived rather than merely being slow.
            poller = zmq.Poller()
            poller.register(transport_a._router, zmq.POLLIN)
            assert poller.poll(2000), "message never reached the ROUTER"

            new_conns = _wait_for_inbound(transport_a)
            assert len(new_conns) == 1
            assert new_conns[0] is not inbound
            msgs = _wait_for_messages(transport_a, new_conns[0], 1)
            assert msgs == [{"type": "connect", "seq": 2}]
        finally:
            transport_a.close()
            transport_b.close()

    @pytest.mark.parametrize("receiver_connection", ["open", "closed"])
    def test_reconnect_before_old_connection_retired(self, receiver_connection):
        """A reconnect gets through while B's ROUTER still holds the old pipe.

        B's ROUTER is not read between the old connection's disconnect and the
        reconnect's handshake, so the old pipe still holds its routing id. B
        may still have its connection for A open (A left without telling it),
        or have closed it already (A told it first).
        """
        transport_a, _ = _make_transport()
        transport_b, port_b = _make_transport()
        monitor = transport_b._router.get_monitor_socket(
            zmq.EVENT_HANDSHAKE_SUCCEEDED | zmq.EVENT_DISCONNECTED
        )
        try:
            peer_b = f"127.0.0.1:{port_b}"
            old = transport_a.connect(peer_b)
            old.send({"type": "connect", "seq": 1})
            _wait_for_router_event(monitor, zmq.EVENT_HANDSHAKE_SUCCEEDED)
            b_old = _wait_for_inbound(transport_b)[0]
            _wait_for_messages(transport_b, b_old, 1)
            if receiver_connection == "closed":
                b_old.mark_dead()
                transport_b.poll()
            old.mark_dead()
            transport_a.poll()
            _wait_for_router_event(monitor, zmq.EVENT_DISCONNECTED)

            new = transport_a.connect(peer_b)
            new.send({"type": "connect", "seq": 2})
            _wait_for_router_event(monitor, zmq.EVENT_HANDSHAKE_SUCCEEDED)

            new_conns = _wait_for_inbound(transport_b)
            assert len(new_conns) == 1
            assert new_conns[0] is not b_old
            msgs = _wait_for_messages(transport_b, new_conns[0], 1)
            assert msgs == [{"type": "connect", "seq": 2}]
            assert not b_old.alive
        finally:
            monitor.close(linger=0)
            transport_a.close()
            transport_b.close()

    def test_old_connection_leftovers_do_not_reach_replacement(self):
        """A's goodbye on the old connection cannot end the new one.

        A sends a disconnect on its old connection and reconnects, and both
        land before B reads its ROUTER again.
        """
        transport_a, _ = _make_transport()
        transport_b, port_b = _make_transport()
        monitor = transport_b._router.get_monitor_socket(zmq.EVENT_HANDSHAKE_SUCCEEDED)
        try:
            peer_b = f"127.0.0.1:{port_b}"
            old = transport_a.connect(peer_b)
            old.send({"type": "connect", "seq": 1})
            _wait_for_router_event(monitor, zmq.EVENT_HANDSHAKE_SUCCEEDED)
            b_old = _wait_for_inbound(transport_b)[0]
            _wait_for_messages(transport_b, b_old, 1)

            old.send({"type": "disconnect"})
            old.mark_dead()
            transport_a.poll()
            new = transport_a.connect(peer_b)
            new.send({"type": "connect", "seq": 2})
            _wait_for_router_event(monitor, zmq.EVENT_HANDSHAKE_SUCCEEDED)

            new_conns = _wait_for_inbound(transport_b)
            assert len(new_conns) == 1
            msgs = _wait_for_messages(transport_b, new_conns[0], 1)
            transport_b.poll()
            msgs += new_conns[0].recv()
            assert msgs == [{"type": "connect", "seq": 2}]
            assert not b_old.alive
        finally:
            monitor.close(linger=0)
            transport_a.close()
            transport_b.close()

    def test_replaced_dealer_cannot_reach_its_replacement(self):
        """Messages from a DEALER the peer has replaced are dropped.

        That covers an older DEALER of the same run, and any DEALER of an
        earlier run, even one first read after the restarted run's.
        """
        transport_b, port_b = _make_transport()
        ctx = zmq.Context()
        peer_a, dealer, listener = _fake_peer(ctx, port_b)
        try:
            old, current = dealer(1, 0), dealer(1, 1)
            _send(current, 1)
            conn = _wait_for_inbound(transport_b)[0]
            assert _wait_for_messages(transport_b, conn, 1) == [{"n": 1}]

            _send(old, 2)
            restarted = dealer(2, 0)
            _send(restarted, 3)
            new = _wait_for_inbound(transport_b)[0]
            assert _wait_for_messages(transport_b, new, 1) == [{"n": 3}]
            assert not conn.alive

            earlier_run = dealer(0, 9)
            _send(current, 4)
            _send(earlier_run, 5)
            _send(restarted, 6)
            assert _wait_for_messages(transport_b, new, 1) == [{"n": 6}]
            assert transport_b._connections[peer_a] is new
        finally:
            transport_b.close()
            ctx.destroy(linger=0)

    def test_earlier_clock_restart_is_locked_out_only_while_old_connection_open(
        self,
    ):
        """A restarted peer whose clock reads earlier is not locked out for good.

        Its DEALERs order before the previous run's, so they are dropped only
        until the connection the previous run fed is gone.
        """
        transport_b, port_b = _make_transport()
        ctx = zmq.Context()
        _, dealer, listener = _fake_peer(ctx, port_b)
        poller = zmq.Poller()
        poller.register(transport_b._router, zmq.POLLIN)
        try:
            previous_run = dealer(2)
            _send(previous_run, 1)
            conn = _wait_for_inbound(transport_b)[0]
            assert _wait_for_messages(transport_b, conn, 1) == [{"n": 1}]

            restarted = dealer(1)
            _send(restarted, 2)
            assert poller.poll(2000), "message never reached the ROUTER"
            assert not transport_b.poll()
            assert conn.alive and not conn.recv()

            conn.mark_dead()
            transport_b.poll()
            _send(restarted, 3)
            new = _wait_for_inbound(transport_b)[0]
            assert _wait_for_messages(transport_b, new, 1) == [{"n": 3}]
        finally:
            transport_b.close()
            ctx.destroy(linger=0)

    def test_released_dealer_cannot_reach_next_connection(self):
        """A DEALER whose connection was released cannot feed the next one.

        B retires A's connection and dials A again; a late message from A's
        old DEALER must not bind B's new connection.
        """
        transport_b, port_b = _make_transport()
        ctx = zmq.Context()
        peer_a, dealer, listener = _fake_peer(ctx, port_b)
        poller = zmq.Poller()
        poller.register(transport_b._router, zmq.POLLIN)
        try:
            old = dealer(1, 0)
            _send(old, 1)
            conn = _wait_for_inbound(transport_b)[0]
            assert _wait_for_messages(transport_b, conn, 1) == [{"n": 1}]
            conn.mark_dead()
            transport_b.poll()

            new_conn = transport_b.connect(peer_a)
            _send(old, 2)
            assert poller.poll(2000), "message never reached the ROUTER"
            assert not transport_b.poll()
            assert not new_conn.recv()

            fresh = dealer(1, 1)
            _send(fresh, 3)
            assert _wait_for_messages(transport_b, new_conn, 1) == [{"n": 3}]
            assert new_conn.alive
        finally:
            transport_b.close()
            ctx.destroy(linger=0)

    def test_late_reply_does_not_bind_the_retry(self):
        """A reply to a connect that timed out cannot feed the retry.

        Bound to that reply, the retry would take the peer's answer to the
        retry for a reconnect, and the two sides would keep replacing each
        other's connections.
        """
        transport_a, _ = _make_transport()
        transport_b, port_b = _make_transport()
        poller = zmq.Poller()
        poller.register(transport_a._router, zmq.POLLIN)
        try:
            peer_b = f"127.0.0.1:{port_b}"
            first = transport_a.connect(peer_b)
            first.send({"type": "connect", "seq": 1})
            b_first = _wait_for_inbound(transport_b)[0]
            first.mark_dead()
            transport_a.poll()

            retry = transport_a.connect(peer_b)
            retry.send({"type": "connect", "seq": 2})
            b_first.send({"type": "connect_ack", "seq": 1})
            assert poller.poll(2000), "late reply never reached the ROUTER"
            transport_a.poll()
            assert not retry.recv()

            b_retry = _wait_for_inbound(transport_b)[0]
            assert b_retry.recv() == [{"type": "connect", "seq": 2}]
            assert not b_first.alive
            b_retry.send({"type": "connect_ack", "seq": 2})
            assert _wait_for_messages(transport_a, retry, 1) == [
                {"type": "connect_ack", "seq": 2}
            ]
            retry.send({"type": "ping"})
            assert _wait_for_messages(transport_b, b_retry, 1) == [{"type": "ping"}]
            assert not transport_a.poll() and not transport_b.poll()
            assert retry.alive and b_retry.alive
        finally:
            transport_a.close()
            transport_b.close()

    def test_unparsable_routing_id_is_dropped(self):
        """A sender whose routing id is not a transport's cannot break poll()."""
        transport_b, port_b = _make_transport()
        ctx = zmq.Context()
        try:
            stray = ctx.socket(zmq.DEALER)
            stray.identity = b"\xff\x01"
            stray.connect(f"tcp://127.0.0.1:{port_b}")
            stray.send(msgspec.msgpack.encode({"type": "connect"}))
            poller = zmq.Poller()
            poller.register(transport_b._router, zmq.POLLIN)
            assert poller.poll(2000), "message never reached the ROUTER"

            assert not transport_b.poll()
            assert not transport_b._connections
        finally:
            transport_b.close()
            ctx.destroy(linger=0)

    def test_close_with_unsent_message_keeps_transport_usable(self, monkeypatch):
        """A connection closed with an unsent message does not wedge the transport.

        A closed DEALER that still holds a message keeps reconnecting to an
        unresponsive peer, and its monitor events then block libzmq's I/O
        thread, so no socket in the context can send or receive again.
        """
        apply_heartbeat = zmq_module._apply_heartbeat

        def apply_heartbeat_fast_handshake(sock: zmq.Socket) -> None:
            apply_heartbeat(sock)
            sock.setsockopt(zmq.HANDSHAKE_IVL, 200)

        monkeypatch.setattr(
            zmq_module, "_apply_heartbeat", apply_heartbeat_fast_handshake
        )
        # Accepts TCP connections but never answers the ZMTP greeting.
        silent = socket.socket()
        silent.bind(("127.0.0.1", 0))
        silent.listen(8)
        transport_a, port_a = _make_transport()
        transport_b, _ = _make_transport()
        wedged = True
        try:
            stale = transport_b.connect(f"127.0.0.1:{silent.getsockname()[1]}")
            stale.send({"type": "stale"})
            stale.close()
            # Several ZMTP handshake timeouts on the closed DEALER.
            time.sleep(1.0)

            conn = transport_b.connect(f"127.0.0.1:{port_a}")
            conn.send({"seq": 1})
            inbound = _wait_for_inbound(transport_a)[0]
            assert _wait_for_messages(transport_a, inbound, 1) == [{"seq": 1}]
            wedged = False
        finally:
            transport_a.close()
            silent.close()
            if wedged:
                _WEDGED_TRANSPORTS.append(transport_b)
            else:
                transport_b.close()

    def test_close_while_connecting_keeps_transport_usable(self):
        """Closing a connection whose TCP connect never completed keeps the
        transport usable.

        A peer address with no host behind it (a departed pod, a lost node)
        never answers the SYN. Tearing down that connect raises EVENT_CLOSED
        on libzmq's I/O thread, and a monitor event sent after its reader is
        closed blocks that thread, so no socket in the context can send or
        receive again.
        """
        # Linux drops SYNs to a listener whose accept queue is full, so a
        # connect to it stays in progress like one to an address with no host.
        full = socket.socket()
        full.bind(("127.0.0.1", 0))
        full.listen(0)
        addr = full.getsockname()
        filler = socket.create_connection(addr, timeout=1.0)
        probe = socket.socket()
        probe.setblocking(False)
        probe.connect_ex(addr)
        _, connected, _ = select.select([], [probe], [], 0.5)
        probe.close()
        if connected:
            filler.close()
            full.close()
            pytest.skip("kernel completes connects to a full accept queue")

        transport_a, port_a = _make_transport()
        transport_b, _ = _make_transport()
        wedged = True
        try:
            pending = transport_b.connect(f"127.0.0.1:{addr[1]}")
            # Let the I/O thread start the TCP connect.
            time.sleep(0.2)
            pending.close()

            conn = transport_b.connect(f"127.0.0.1:{port_a}")
            conn.send({"seq": 1})
            inbound = _wait_for_inbound(transport_a)[0]
            assert _wait_for_messages(transport_a, inbound, 1) == [{"seq": 1}]
            wedged = False
        finally:
            transport_a.close()
            filler.close()
            full.close()
            if wedged:
                _WEDGED_TRANSPORTS.append(transport_b)
            else:
                transport_b.close()


class TestReleasedConnectionNotice:
    """A side that drops a connection can tell the peer on the peer's own one."""

    @pytest.mark.parametrize("state", ["open", "dead", "closed"])
    def test_tell_released_reaches_the_peers_own_connection(self, state):
        """It works when this side's own DEALER is already lost or closed."""
        transport, port = _make_transport()
        ctx = zmq.Context()
        _, dealer, listener = _fake_peer(ctx, port)
        try:
            sock = dealer(1)
            _send(sock, 1)
            conn = _wait_for_inbound(transport)[0]
            if state != "open":
                conn.mark_dead()
            if state == "closed":
                transport.poll()
            conn.tell_released()
            assert sock.poll(2000), "the peer was not told"
            assert sock.recv_multipart() == [zmq_module._RELEASED]
        finally:
            transport.close()
            ctx.destroy(linger=0)

    def test_tell_released_before_the_peer_answered_does_nothing(self):
        transport, _ = _make_transport()
        try:
            transport.connect("127.0.0.1:1").tell_released()
        finally:
            transport.close()

    @pytest.mark.parametrize("swept_before_answer", [True, False])
    def test_loss_before_the_first_message_is_read_ends_the_connection(
        self, swept_before_answer
    ):
        """The peer is gone before this side knows its DEALER."""
        transport_a, _ = _make_transport()
        transport_b, port_b = _make_transport()
        monitor = transport_b._router.get_monitor_socket(zmq.EVENT_DISCONNECTED)
        try:
            conn_a = transport_a.connect(f"127.0.0.1:{port_b}")
            conn_a.send({"n": 1})
            assert transport_b._router.poll(2000), "message never arrived"
            conn_a.close()
            if swept_before_answer:
                transport_a.poll()
            assert monitor.poll(2000), "the DEALER never disconnected"

            conn_b = _wait_for_inbound(transport_b)[0]
            conn_b.send({"n": 2})
            assert transport_a._router.poll(2000), "answer never arrived"
            transport_a.poll()
            assert conn_b._sockets.dealer.poll(2000), "the peer was not told"
            transport_b.poll()
            assert not conn_b.alive
        finally:
            transport_b._router.disable_monitor()
            transport_a.close()
            transport_b.close()

    def test_late_message_to_an_answered_connection_sends_no_notice(self):
        """Its WRITE may still run, which only its session knows."""
        transport_a, _ = _make_transport()
        transport_b, port_b = _make_transport()
        try:
            # An earlier attempt that was released unanswered changes nothing.
            transport_a.connect(f"127.0.0.1:{port_b}").close()
            conn_a = transport_a.connect(f"127.0.0.1:{port_b}")
            conn_a.send({"n": 1})
            conn_b = _wait_for_inbound(transport_b)[0]
            conn_b.send({"n": 2})
            _wait_for_messages(transport_a, conn_a, 1)
            conn_a.mark_dead()
            transport_a.poll()

            conn_b.send({"n": 3})
            assert transport_a._router.poll(2000), "late message never arrived"
            transport_a.poll()
            # Sent last on the same route, so a notice would arrive before it.
            transport_a._router.send_multipart([conn_a._peer_dealer.encode(), b"end"])
            assert conn_b._sockets.dealer.poll(2000)
            assert conn_b._sockets.dealer.recv() == b"end"
        finally:
            transport_a.close()
            transport_b.close()

    def test_notice_keeps_messages_that_arrived_before_it(self, monkeypatch):
        """Both land after poll() has read the ROUTER."""
        transport, port = _make_transport()
        ctx = zmq.Context()
        _, dealer, listener = _fake_peer(ctx, port)
        try:
            sock = dealer(1)
            _send(sock, 1)
            conn = _wait_for_inbound(transport)[0]
            assert _wait_for_messages(transport, conn, 1) == [{"n": 1}]
            conn.send({"n": 0})
            assert listener.poll(2000), "B's own connection to A never opened"
            own_id, _ = listener.recv_multipart()

            recv_router = transport._recv_router

            def recv_then_peer_releases():
                recv_router()
                _send(sock, 2)
                assert transport._router.poll(2000), "message never arrived"
                listener.send_multipart([own_id, zmq_module._RELEASED])
                assert conn._sockets.dealer.poll(2000), "notice never arrived"

            with monkeypatch.context() as m:
                m.setattr(transport, "_recv_router", recv_then_peer_releases)
                transport.poll()
            transport.poll()
            assert not conn.alive
            assert conn.recv() == [{"n": 2}]
        finally:
            transport.close()
            ctx.destroy(linger=0)

    def test_unknown_message_is_ignored(self):
        """A later version may send more to this side's DEALER."""
        from unittest.mock import MagicMock

        transport, port = _make_transport()
        ctx = zmq.Context()
        _, dealer, listener = _fake_peer(ctx, port)
        try:
            sock = dealer(1)
            _send(sock, 1)
            conn = _wait_for_inbound(transport)[0]
            assert _wait_for_messages(transport, conn, 1) == [{"n": 1}]
            conn.send({"n": 0})
            assert listener.poll(2000), "B's own connection to A never opened"
            own_id, _ = listener.recv_multipart()

            for unknown in ([b""], [b"new"], [zmq_module._RELEASED, b"new"]):
                listener.send_multipart([own_id, *unknown])
                assert conn._sockets.dealer.poll(2000), "message never arrived"
                transport.poll()
                assert conn.alive
            _send(sock, 2)
            assert _wait_for_messages(transport, conn, 1) == [{"n": 2}]

            # One poll() finds a notice that is waiting behind an unknown message.
            def recv_when_next_waits(flags):
                frames = own.recv_multipart(flags)
                assert frames == [zmq_module._RELEASED] or own.poll(2000), "no notice"
                return frames

            own = conn._sockets.dealer
            conn._sockets.dealer = MagicMock(
                wraps=own, recv_multipart=recv_when_next_waits
            )
            listener.send_multipart([own_id, b"new"])
            listener.send_multipart([own_id, zmq_module._RELEASED])
            assert own.poll(2000), "message never arrived"
            transport.poll()
            assert not conn.alive
        finally:
            transport.close()
            ctx.destroy(linger=0)

    def test_notice_does_not_end_the_peers_next_connection(self):
        """The peer released a connection it never answered, then opened its own.

        One poll() sees the notice and the new connection's first message.
        """
        transport, port = _make_transport()
        ctx = zmq.Context()
        peer_id, dealer, listener = _fake_peer(ctx, port)
        try:
            unanswered = transport.connect(peer_id)
            unanswered.send({"n": 0})
            assert listener.poll(2000), "the connection never opened"
            own_id, _ = listener.recv_multipart()
            listener.send_multipart([own_id, zmq_module._RELEASED])
            assert unanswered._sockets.dealer.poll(2000), "notice never arrived"
            opener = dealer(1)
            _send(opener, 1)
            assert transport._router.poll(2000), "message never arrived"

            (conn,) = transport.poll()
            assert not unanswered.alive
            transport.poll()
            assert conn.alive
            assert conn.recv() == [{"n": 1}]
        finally:
            transport.close()
            ctx.destroy(linger=0)


class TestExpandedMonitorEvents:
    """The monitor mask includes EVENT_DISCONNECTED and EVENT_CLOSED so
    both are treated as fatal."""

    def test_fatal_events_include_disconnected_and_closed(self):
        from vllm.v1.kv_offload.tiering.p2p.control.zmq import (
            _FATAL_MONITOR_EVENTS,
        )

        assert zmq.EVENT_DISCONNECTED in _FATAL_MONITOR_EVENTS
        assert zmq.EVENT_CLOSED in _FATAL_MONITOR_EVENTS

    def test_monitor_mask_covers_fatal_events(self):
        from vllm.v1.kv_offload.tiering.p2p.control.zmq import (
            _FATAL_MONITOR_EVENTS,
            _MONITOR_EVENT_MASK,
        )

        for ev in _FATAL_MONITOR_EVENTS:
            assert _MONITOR_EVENT_MASK & ev == ev

    def test_disconnect_detected_after_peer_shutdown(self):
        """When a peer's transport closes, the outbound connection is
        eventually marked dead by the monitor."""
        transport_a, port_a = _make_transport()
        transport_b, _ = _make_transport()

        try:
            conn_out = transport_b.connect(f"127.0.0.1:{port_a}")
            conn_out.send({"type": "hello"})
            _wait_for_inbound(transport_a)

            transport_a.close()

            end = time.monotonic() + 15
            while conn_out.alive and time.monotonic() < end:
                transport_b.poll()
                time.sleep(0.05)

            assert not conn_out.alive
        finally:
            transport_b.close()
