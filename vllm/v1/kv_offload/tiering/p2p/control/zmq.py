# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZMQ-based transport layer for P2P KV cache sharing.

Provides ZmqConnection (per-peer messaging) and ZmqTransport (connection
management). Message-content agnostic.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import msgspec
import zmq
import zmq.utils.monitor

from vllm.logger import init_logger
from vllm.v1.kv_offload.tiering.p2p.control.base import (
    ControlConnection,
    ControlTransport,
)

logger = init_logger(__name__)

_HEARTBEAT_IVL_MS = 2000
_HEARTBEAT_TIMEOUT_MS = 10000
_HEARTBEAT_TTL_MS = 10000

# Messages a DEALER queues for its peer before send() raises. Control messages
# are small, so a full queue means the peer has stopped reading, not a burst.
# Set explicitly so the fail-fast bound does not depend on libzmq's default.
_SNDHWM = 1000
# How long a closed DEALER keeps flushing queued messages, such as the
# best-effort DisconnectMsg. Bounded: with the default (-1), messages queued
# for an unreachable peer make Context.destroy() hang forever, since its
# linger only applies to sockets that are still open.
_DEALER_LINGER_MS = 500

# Events that indicate a fatal connection failure — the peer will never
# become reachable through this socket.
_FATAL_MONITOR_EVENTS: frozenset[int] = frozenset()  # populated after import

# Shared sentinels returned when there is nothing to report.
_EMPTY_INBOX: tuple[dict, ...] = ()
_EMPTY_NEW_CONNECTIONS: tuple[ControlConnection, ...] = ()


def _build_fatal_events() -> frozenset[int]:
    events = {zmq.EVENT_DISCONNECTED, zmq.EVENT_CLOSED}
    for attr in (
        "EVENT_HANDSHAKE_FAILED_AUTH",
        "EVENT_HANDSHAKE_FAILED_PROTOCOL",
        "EVENT_HANDSHAKE_FAILED_NO_DETAIL",
    ):
        val = getattr(zmq, attr, None)
        if val is not None:
            events.add(val)
    return frozenset(events)


_FATAL_MONITOR_EVENTS = _build_fatal_events()

_MONITOR_EVENT_MASK: int = 0
for _ev in _FATAL_MONITOR_EVENTS:
    _MONITOR_EVENT_MASK |= _ev


def _tcp_addr(host: str, port: int | str) -> str:
    return f"tcp://{host}:{port}"


def _apply_heartbeat(sock: zmq.Socket) -> None:
    sock.setsockopt(zmq.HEARTBEAT_IVL, _HEARTBEAT_IVL_MS)
    sock.setsockopt(zmq.HEARTBEAT_TIMEOUT, _HEARTBEAT_TIMEOUT_MS)
    sock.setsockopt(zmq.HEARTBEAT_TTL, _HEARTBEAT_TTL_MS)


@dataclass(slots=True)
class _Sockets:
    dealer: zmq.Socket
    monitor: zmq.Socket


class _RoutingId(NamedTuple):
    """ROUTER-visible id of one DEALER: unique per connection, ordered per peer.

    A ROUTER silently drops a connection whose id it still holds for an older
    one, so a reconnect must never reuse an id.
    """

    peer_id: str
    # The transport's start time, so a restarted peer's ids order after its
    # previous run's.
    incarnation: int
    # Increases with every connection the transport opens.
    seq: int
    # For the DEALER of an inbound connection: (incarnation, seq) of the
    # receiver's DEALER it answers. None for a DEALER that opens a connection.
    replies_to: tuple[int, int] | None = None

    @property
    def nonce(self) -> tuple[int, int]:
        """Orders the DEALERs of one peer."""
        return self.incarnation, self.seq

    def encode(self) -> bytes:
        reply = "" if self.replies_to is None else ">{}.{}".format(*self.replies_to)
        return f"{self.peer_id}#{self.incarnation}.{self.seq}{reply}".encode()

    @classmethod
    def decode(cls, identity: bytes) -> _RoutingId | None:
        peer_id, _, nonces = identity.decode(errors="replace").rpartition("#")
        own, is_reply, reply = nonces.partition(">")
        own_nonce = _decode_nonce(own)
        replies_to = _decode_nonce(reply) if is_reply else None
        _, colon, port = peer_id.rpartition(":")
        if (
            not (colon and port.isdecimal())
            or own_nonce is None
            or (is_reply and replies_to is None)
        ):
            return None
        return cls(peer_id, *own_nonce, replies_to)


def _decode_nonce(nonce: str) -> tuple[int, int] | None:
    incarnation, _, seq = nonce.partition(".")
    if not (incarnation.isdecimal() and seq.isdecimal()):
        return None
    return int(incarnation), int(seq)


class ZmqConnection(ControlConnection):
    """Bidirectional message channel to a single remote peer."""

    def __init__(self, peer_id: str, sockets: _Sockets) -> None:
        super().__init__(peer_id)
        self._sockets = sockets
        # The peer DEALER whose messages this connection receives; set by
        # ZmqTransport. None on an outbound connection until the peer answers.
        self._peer_dealer: _RoutingId | None = None
        # (incarnation, seq) of this side's DEALER; set by ZmqTransport.
        self._own_dealer: tuple[int, int] = (0, 0)
        # _dead: the peer is gone. _closed: the sockets have been released.
        # Distinct, so mark_dead() cannot turn close() into a no-op and leak
        # the DEALER and its monitor socket.
        self._dead = False
        self._closed = False
        self._inbox: list[dict] = []

    def send(self, msg: dict) -> None:
        """Send a msgpack-encoded message to this peer.

        Never blocks: callers hold the tiering manager lock. Raises
        ConnectionError once _SNDHWM messages are queued for the peer, so the
        owning session marks the connection dead instead of stalling.
        """
        if not self.alive:
            raise RuntimeError(
                f"ZmqConnection: send on closed connection to {self.peer_id}"
            )
        data = msgspec.msgpack.encode(msg)
        try:
            self._sockets.dealer.send(data, zmq.NOBLOCK)
        except zmq.Again as exc:
            raise ConnectionError(
                f"ZmqConnection: send queue to {self.peer_id} is full"
            ) from exc

    def recv(self) -> Sequence[dict]:
        """Drain and return all buffered incoming messages."""
        if not self._inbox:
            return _EMPTY_INBOX
        msgs = self._inbox
        self._inbox = []
        return msgs

    @property
    def alive(self) -> bool:
        return not (self._dead or self._closed)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._dead = True
        logger.info("ZmqConnection: closing connection to %s", self.peer_id)
        # libzmq sends monitor events with a blocking send from its I/O
        # thread, so an event raised after the reader is closed (EVENT_CLOSED
        # for a connect still in progress) blocks every socket in the context.
        self._sockets.dealer.disable_monitor()
        self._sockets.monitor.close()
        self._sockets.dealer.close()

    def enqueue(self, msg: dict) -> None:
        """Buffer an incoming message."""
        self._inbox.append(msg)

    def mark_dead(self) -> None:
        """Mark connection as disconnected.

        Only flips liveness: the sockets stay open until close() releases
        them, so the owner can still drain recv() before tearing down.
        """
        self._dead = True

    @property
    def monitor_socket(self) -> zmq.Socket:
        """Monitor socket for disconnect detection (used by ZmqTransport)."""
        return self._sockets.monitor


class ZmqTransport(ControlTransport):
    """ZMQ implementation of ControlTransport.

    Manages a ROUTER socket for accepting connections and DEALER sockets
    for outbound connections. Message-content agnostic.
    """

    def __init__(self, local_id: str, host: str, port: int) -> None:
        self._local_id = local_id
        self._closed = False

        self._connections: dict[str, ZmqConnection] = {}
        # Per peer: the new DEALER that will open an inbound connection, and
        # the messages it has sent so far.
        self._pending_inbound: dict[str, tuple[_RoutingId, list[dict]]] = {}
        # Per peer: the newest DEALER it has opened to this ROUTER.
        self._newest_dealers: dict[str, _RoutingId] = {}
        self._incarnation = time.time_ns()
        # Numbers each opened connection: its routing id and its inproc
        # monitor endpoint must both differ from every earlier connection's.
        self._connection_seq = 0
        # The fd of the inbound TCP connection each peer DEALER sends on: the
        # ROUTER's monitor names a lost connection only by its fd.
        self._inbound_fds: dict[_RoutingId, int] = {}
        # Peer DEALERs whose TCP connection was lost, until poll() acts on them.
        self._lost_dealers: list[_RoutingId] = []

        self._zmq_ctx = zmq.Context()
        try:
            self._router: zmq.Socket = self._zmq_ctx.socket(zmq.ROUTER)
            _apply_heartbeat(self._router)
            monitor_addr = "inproc://p2p-router-monitor"
            self._router.monitor(monitor_addr, zmq.EVENT_DISCONNECTED)
            self._router_monitor: zmq.Socket = self._zmq_ctx.socket(zmq.PAIR)
            # Unbounded: a full queue would block libzmq's I/O thread, and any
            # TCP client can add events while nobody polls.
            self._router_monitor.setsockopt(zmq.RCVHWM, 0)
            self._router_monitor.connect(monitor_addr)
            bind_addr = _tcp_addr(host, port)
            self._router.bind(bind_addr)
        except Exception:
            self._zmq_ctx.destroy(linger=0)
            raise
        logger.info("ZmqTransport %s: ROUTER bound on %s", self._local_id, bind_addr)

    # ------------------------------------------------------------------
    # ZmqConnection lifecycle
    # ------------------------------------------------------------------

    def connect(self, peer_id: str) -> ZmqConnection:
        """Open an outbound connection to a remote peer.

        A dead connection can still be registered: its owning session may mark
        it dead after this tick's sweep already ran, and poll() only
        unregisters it on the next pass. Retire such an entry instead of
        asserting, so a reconnect landing in that window succeeds. A live
        entry is still a genuine duplicate.
        """
        existing = self._connections.get(peer_id)
        if existing is not None:
            assert not existing.alive, f"ZmqConnection to {peer_id} already exists"
            logger.info(
                "ZmqTransport %s: retiring dead connection to %s before reconnect",
                self._local_id,
                peer_id,
            )
            self._release(peer_id)
        logger.info(
            "ZmqTransport %s: opening OUTBOUND connection to %s",
            self._local_id,
            peer_id,
        )
        return self._open_connection(peer_id, direction="outbound")

    def poll(self) -> Sequence[ControlConnection]:
        """Process all pending I/O. Returns newly accepted connections.

        - Receives messages (buffered in each connection's inbox)
        - Creates connections for new inbound peers (connect msg in inbox)
        - Checks monitors for disconnections
        - Removes and closes dead connections
        """
        # Before the ROUTER, so that what a lost peer sent last is still read.
        self._read_router_monitor()
        self._recv_router()
        self._mark_lost_connections()
        self._check_monitors()
        self._sweep_dead_connections()

        # Create connections for new inbound peers
        if not self._pending_inbound:
            return _EMPTY_NEW_CONNECTIONS
        pending = self._pending_inbound
        self._pending_inbound = {}
        new_connections: list[ControlConnection] | None = None
        for peer_id, (routing_id, msgs) in pending.items():
            # A connection it replaced was marked dead and has been swept.
            assert peer_id not in self._connections, peer_id
            logger.info(
                "ZmqTransport %s: accepting INBOUND connection from %s",
                self._local_id,
                peer_id,
            )
            try:
                conn = self._open_connection(
                    peer_id,
                    direction="inbound",
                    replies_to=routing_id.nonce,
                )
            except zmq.ZMQError as exc:
                logger.debug(
                    "ZmqTransport %s: failed to accept INBOUND connection from %s: %s",
                    self._local_id,
                    peer_id,
                    exc,
                )
                continue
            conn._peer_dealer = routing_id
            for msg in msgs:
                conn.enqueue(msg)
            if new_connections is None:
                new_connections = []
            new_connections.append(conn)

        return (
            new_connections if new_connections is not None else _EMPTY_NEW_CONNECTIONS
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        for conn in self._connections.values():
            conn.close()
        self._connections.clear()

        self._router.setsockopt(zmq.LINGER, 0)
        self._router.close()
        self._zmq_ctx.destroy(linger=0)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _open_connection(
        self,
        peer_id: str,
        direction: str = "outbound",
        replies_to: tuple[int, int] | None = None,
    ) -> ZmqConnection:
        """Create a DEALER socket + monitor and register the connection."""
        host, port_str = peer_id.rsplit(":", 1)
        dealer_addr = _tcp_addr(host, port_str)

        logger.debug(
            "ZmqTransport %s: creating DEALER for %s peer %s -> %s",
            self._local_id,
            direction,
            peer_id,
            dealer_addr,
        )

        seq = self._connection_seq
        self._connection_seq += 1
        dealer = self._zmq_ctx.socket(zmq.DEALER)
        monitor_enabled = False
        monitor_sock: zmq.Socket | None = None
        try:
            _apply_heartbeat(dealer)
            dealer.identity = _RoutingId(
                self._local_id, self._incarnation, seq, replies_to
            ).encode()
            # ZMQ_IMMEDIATE stays 0: messages queue before the TCP connect
            # completes, so the ConnectMsg sent right after connect() fits.
            dealer.setsockopt(zmq.SNDHWM, _SNDHWM)
            dealer.setsockopt(zmq.LINGER, _DEALER_LINGER_MS)

            # Unique per connection, not per peer: libzmq releases an inproc
            # endpoint on its reaper thread after the DEALER's close() has
            # already returned, so reusing the peer-derived address on a
            # reconnect races that teardown and fails with EADDRINUSE.
            safe_id = peer_id.replace(":", "-").replace("/", "-")
            monitor_addr = f"inproc://p2p-monitor-{safe_id}-{seq}"
            dealer.monitor(monitor_addr, _MONITOR_EVENT_MASK)
            monitor_enabled = True

            monitor_sock = self._zmq_ctx.socket(zmq.PAIR)
            monitor_sock.connect(monitor_addr)

            dealer.connect(dealer_addr)
        except Exception:
            if monitor_enabled:
                with contextlib.suppress(zmq.ZMQError):
                    dealer.disable_monitor()
            if monitor_sock is not None:
                monitor_sock.close(linger=0)
            dealer.close(linger=0)
            raise

        sockets = _Sockets(dealer=dealer, monitor=monitor_sock)
        conn = ZmqConnection(peer_id, sockets)
        conn._own_dealer = (self._incarnation, seq)
        self._connections[peer_id] = conn
        logger.info(
            "ZmqTransport %s: %s connection established to %s (active connections: %d)",
            self._local_id,
            direction,
            peer_id,
            len(self._connections),
        )
        return conn

    def _sweep_dead_connections(self) -> None:
        """Unregister and release every connection that is no longer alive."""
        for pid in [p for p, c in self._connections.items() if not c.alive]:
            self._release(pid)

    def _release(self, peer_id: str) -> None:
        """Unregister and close a dead connection."""
        self._connections.pop(peer_id).close()

    def _recv_router(self) -> None:
        """Non-blocking: receive all pending messages from ROUTER."""
        while True:
            try:
                frames = self._router.recv_multipart(zmq.NOBLOCK, copy=False)
            except zmq.Again:
                break
            except zmq.ZMQError as exc:
                logger.warning("ZmqTransport %s: recv error: %s", self._local_id, exc)
                break

            if len(frames) != 2:
                logger.warning(
                    "ZmqTransport %s: dropping message with %d frames (expected 2)",
                    self._local_id,
                    len(frames),
                )
                continue

            identity, data = (frame.bytes for frame in frames)
            routing_id = _RoutingId.decode(identity)
            if routing_id is None:
                logger.warning(
                    "ZmqTransport %s: dropping message from unknown sender %r",
                    self._local_id,
                    identity,
                )
                continue

            logger.debug(
                "ZmqTransport %s: ROUTER recv from %s (%d bytes)",
                self._local_id,
                routing_id,
                len(data),
            )

            if routing_id not in self._inbound_fds:
                # The fd may be reused. Its earlier owners' events are already
                # queued, so consume them before this DEALER claims it.
                self._read_router_monitor()
                self._inbound_fds[routing_id] = frames[1].get(zmq.SRCFD)

            try:
                msg = msgspec.msgpack.decode(data)
            except Exception as exc:
                logger.warning(
                    "ZmqTransport %s: failed to decode message from %s: %s",
                    self._local_id,
                    routing_id,
                    exc,
                )
                continue

            self._route(routing_id, msg)

    def _route(self, routing_id: _RoutingId, msg: dict) -> None:
        """Deliver a message to the connection its DEALER feeds.

        Each peer DEALER feeds exactly one connection, and its traffic ends
        with that connection. A reply feeds only the connection it answers. A
        DEALER that opens a connection and is newer than every one seen from
        the peer means the peer reconnected: it binds a connection still
        waiting for the peer's reply, or else replaces the peer's connection.
        """
        peer_id = routing_id.peer_id
        conn = self._connections.get(peer_id)
        if routing_id.replies_to is not None:
            # A late reply to a released connection cannot bind its retry.
            if (
                conn is not None
                and conn._own_dealer == routing_id.replies_to
                and conn._peer_dealer in (None, routing_id)
            ):
                conn._peer_dealer = routing_id
                conn.enqueue(msg)
            else:
                logger.debug(
                    "ZmqTransport %s: dropping reply from %s: its connection is gone",
                    self._local_id,
                    routing_id,
                )
            return
        pending = self._pending_inbound.get(peer_id)
        newest = self._newest_dealers.get(peer_id)
        newer = (
            newest is None
            or routing_id.nonce > newest.nonce
            # A restart whose clock reads earlier than its previous run's gets
            # through once that run's connection is gone.
            or (
                routing_id.incarnation != newest.incarnation
                and (conn is None or conn._peer_dealer != newest)
                and (pending is None or pending[0] != newest)
            )
        )
        if newer:
            self._newest_dealers[peer_id] = routing_id
        if conn is not None and conn._peer_dealer == routing_id:
            conn.enqueue(msg)
        elif pending is not None and pending[0] == routing_id:
            pending[1].append(msg)
        elif not newer:
            logger.debug(
                "ZmqTransport %s: dropping message from %s: no connection takes it",
                self._local_id,
                routing_id,
            )
        elif conn is not None and conn.alive and conn._peer_dealer is None:
            conn._peer_dealer = routing_id
            conn.enqueue(msg)
        else:
            if conn is not None and conn.alive:
                logger.info(
                    "ZmqTransport %s: %s reconnected; retiring its old connection",
                    self._local_id,
                    peer_id,
                )
                conn.mark_dead()
            self._pending_inbound[peer_id] = (routing_id, [msg])

    def _read_router_monitor(self) -> None:
        """Non-blocking: collect the peer DEALERs whose connection was lost."""
        while True:
            try:
                event = zmq.utils.monitor.recv_monitor_message(
                    self._router_monitor, zmq.NOBLOCK
                )
            except zmq.Again:
                return
            fd = event["value"]
            for routing_id in [r for r, f in self._inbound_fds.items() if f == fd]:
                del self._inbound_fds[routing_id]
                self._lost_dealers.append(routing_id)

    def _mark_lost_connections(self) -> None:
        """Mark dead each connection fed by a lost DEALER.

        The peer has dropped its session with that DEALER, and cannot say so.
        """
        for routing_id in self._lost_dealers:
            conn = self._connections.get(routing_id.peer_id)
            if conn is not None and conn._peer_dealer == routing_id:
                logger.debug(
                    "ZmqTransport %s: lost the connection from %s",
                    self._local_id,
                    routing_id,
                )
                conn.mark_dead()
        self._lost_dealers.clear()

    def _check_monitors(self) -> None:
        """Non-blocking: check all monitor sockets for fatal events."""
        for conn in self._connections.values():
            if not conn.alive:
                continue
            while True:
                try:
                    event = zmq.utils.monitor.recv_monitor_message(
                        conn.monitor_socket, zmq.NOBLOCK
                    )
                except zmq.Again:
                    break
                except zmq.ZMQError as exc:
                    logger.warning(
                        "ZmqTransport %s: monitor error for peer %s: %s",
                        self._local_id,
                        conn.peer_id,
                        exc,
                    )
                    break

                ev = event["event"]
                if ev in _FATAL_MONITOR_EVENTS:
                    logger.debug(
                        "ZmqTransport %s: peer %s fatal event 0x%x",
                        self._local_id,
                        conn.peer_id,
                        ev,
                    )
                    conn.mark_dead()
                    break
