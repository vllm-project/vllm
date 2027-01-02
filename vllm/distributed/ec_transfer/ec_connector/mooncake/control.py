# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZMQ control plane for Mooncake encoder-cache reservations and events.

Tensor bytes never travel through this module.  It coordinates destination
reservations, completion/cancellation, TP-shard discovery, and readiness
notifications while `transfer` owns the Mooncake data plane.
"""

from __future__ import annotations

import contextlib
import errno
import math
import queue
import socket
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import Executor, Future, InvalidStateError
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import zmq
from zmq.utils.monitor import recv_monitor_message

from vllm.logger import init_logger
from vllm.utils.network_utils import make_zmq_path

logger = init_logger(__name__)

_MAX_PENDING_EVENTS = 4096
_MAX_CONTROL_CONNECTIONS_PER_CLIENT = 256
_CONTROL_POLL_INTERVAL_MS = 20
_HEARTBEAT_IVL_MS = 2000
_HEARTBEAT_TIMEOUT_MS = 4000
_HEARTBEAT_TTL_MS = 8000
_REQUEST_WAIT_GRACE_SECONDS = 1
_MAX_CACHED_TOPOLOGIES = 256
_RESERVATION_REAP_INTERVAL_SECONDS = 1


ControlRequest = dict[str, Any]
ControlResponse = dict[str, Any]


class ControlRequestError(RuntimeError):
    """Raised when a Consumer control shard explicitly rejects a request."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class ConsumerPoolFullError(RuntimeError):
    """Raised when the Consumer receive pool is transiently full."""


@dataclass
class _PendingControlRequest:
    payload: ControlRequest
    future: Future[ControlResponse]
    deadline: float


@dataclass
class _ControlPeerState:
    pending: deque[_PendingControlRequest] = field(default_factory=deque)
    socket: zmq.Socket | None = None
    monitor: zmq.Socket | None = None
    active: _PendingControlRequest | None = None


class ControlClient:
    """Send synchronous requests through one monitored REQ socket per peer.

    All ZeroMQ sockets are owned by one I/O thread. Callers may issue requests
    from multiple executor threads; requests to the same peer are serialized
    while requests to different peers can be in flight concurrently.
    """

    def __init__(self, timeout_ms: int) -> None:
        self._timeout_ms = timeout_ms
        self._requests: queue.Queue[
            tuple[str, ControlRequest, Future[ControlResponse], float] | None
        ] = queue.Queue()
        self._lifecycle_lock = threading.Lock()
        self._closed = False
        self._topologies: OrderedDict[str, tuple[str, ...]] = OrderedDict()
        self._topologies_lock = threading.Lock()
        self._topology_sequence = 0
        self._active_discoveries: set[int] = set()
        self._endpoint_invalidations: OrderedDict[str, int] = OrderedDict()
        self._ready = threading.Event()
        self._startup_error: Exception | None = None
        self._thread = threading.Thread(
            target=self._run,
            name="ec-mooncake-control-client",
            daemon=True,
        )
        self._wake_r, self._wake_w = socket.socketpair()
        try:
            self._wake_r.setblocking(False)
            self._wake_w.setblocking(False)
            self._thread.start()
        except Exception:
            self._wake_r.close()
            self._wake_w.close()
            raise
        if not self._ready.wait(timeout=5):
            self.close()
            raise RuntimeError("EC Mooncake control client failed to start")
        if self._startup_error is not None:
            self.close()
            raise RuntimeError("EC Mooncake control client failed to start") from (
                self._startup_error
            )

    def _run(self) -> None:
        context: zmq.Context | None = None
        poller = zmq.Poller()
        peers: OrderedDict[str, _ControlPeerState] = OrderedDict()
        socket_to_peer: dict[zmq.Socket, str] = {}
        monitor_to_peer: dict[zmq.Socket, str] = {}
        connection_count = 0
        monitor_sequence = 0
        terminal_error: Exception | None = None

        def set_result(future: Future[ControlResponse], value: ControlResponse) -> None:
            with contextlib.suppress(InvalidStateError):
                future.set_result(value)

        def set_exception(future: Future[ControlResponse], error: Exception) -> None:
            with contextlib.suppress(InvalidStateError):
                future.set_exception(error)

        def close_connection(
            addr: str,
            peer: _ControlPeerState,
            error: Exception | None = None,
            *,
            invalidate_topology: bool = False,
        ) -> None:
            nonlocal connection_count
            if invalidate_topology:
                self._invalidate_topology(addr)
            active, peer.active = peer.active, None
            if active is not None and error is not None:
                set_exception(active.future, error)

            socket, peer.socket = peer.socket, None
            monitor, peer.monitor = peer.monitor, None
            if socket is not None:
                with contextlib.suppress(Exception):
                    poller.unregister(socket)
                socket_to_peer.pop(socket, None)
                with contextlib.suppress(Exception):
                    socket.disable_monitor()
                if monitor is not None and not self._closed:
                    # Drain the stop event before opening a replacement. During
                    # shutdown no replacement is opened, so skip this wait.
                    stop_deadline = time.monotonic() + 0.1
                    while time.monotonic() < stop_deadline:
                        try:
                            if not monitor.poll(timeout=5, flags=zmq.POLLIN):
                                continue
                            event = recv_monitor_message(monitor, flags=zmq.NOBLOCK)
                            if event["event"] == zmq.EVENT_MONITOR_STOPPED:
                                break
                        except zmq.Again:
                            continue
                        except Exception:
                            break
                with contextlib.suppress(Exception):
                    socket.close(linger=0)
                connection_count -= 1

            if monitor is not None:
                with contextlib.suppress(Exception):
                    poller.unregister(monitor)
                monitor_to_peer.pop(monitor, None)
                with contextlib.suppress(Exception):
                    monitor.close(linger=0)

        def open_connection(addr: str, peer: _ControlPeerState) -> None:
            nonlocal connection_count, monitor_sequence
            assert context is not None
            socket = context.socket(zmq.REQ)
            monitor: zmq.Socket | None = None
            monitor_addr = f"inproc://ec-mooncake-control-{id(self)}-{monitor_sequence}"
            monitor_sequence += 1
            try:
                socket.setsockopt(zmq.IPV6, 1)
                socket.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
                socket.setsockopt(zmq.SNDTIMEO, self._timeout_ms)
                socket.setsockopt(zmq.LINGER, 0)
                socket.monitor(
                    monitor_addr,
                    zmq.EVENT_DISCONNECTED | zmq.EVENT_MONITOR_STOPPED,
                )
                monitor = context.socket(zmq.PAIR)
                monitor.connect(monitor_addr)
                socket.connect(addr)
                poller.register(monitor, zmq.POLLIN)
            except Exception:
                if monitor is not None:
                    with contextlib.suppress(Exception):
                        monitor.close(linger=0)
                with contextlib.suppress(Exception):
                    socket.disable_monitor()
                with contextlib.suppress(Exception):
                    socket.close(linger=0)
                raise

            peer.socket = socket
            peer.monitor = monitor
            socket_to_peer[socket] = addr
            assert monitor is not None
            monitor_to_peer[monitor] = addr
            connection_count += 1

        def evict_idle_connection(excluding: str) -> bool:
            for old_addr, old_peer in peers.items():
                if old_addr == excluding:
                    continue
                if (
                    old_peer.socket is not None
                    and old_peer.active is None
                    and not old_peer.pending
                ):
                    close_connection(old_addr, old_peer)
                    del peers[old_addr]
                    return True
            return False

        wake_fd = self._wake_r.fileno()
        try:
            context = zmq.Context()
            # libzmq ignores heartbeat options set after a socket connects.
            context.setsockopt(zmq.HEARTBEAT_IVL, _HEARTBEAT_IVL_MS)
            context.setsockopt(zmq.HEARTBEAT_TIMEOUT, _HEARTBEAT_TIMEOUT_MS)
            context.setsockopt(zmq.HEARTBEAT_TTL, _HEARTBEAT_TTL_MS)
            # A monitored connection uses the REQ socket, the application's
            # PAIR socket, and libzmq's internal monitor socket. Keep extra
            # headroom for monitor teardown and connection replacement.
            max_sockets = context.get(zmq.MAX_SOCKETS)
            max_connections = min(_MAX_CONTROL_CONNECTIONS_PER_CLIENT, max_sockets // 4)
            if max_connections < 1:
                raise zmq.ZMQError(errno.EMFILE)
            poller.register(wake_fd, zmq.POLLIN)
            self._ready.set()

            while True:
                stop_requested = False
                while True:
                    try:
                        item = self._requests.get_nowait()
                    except queue.Empty:
                        break
                    if item is None:
                        stop_requested = True
                        break
                    addr, payload, future, deadline = item
                    if future.cancelled():
                        continue
                    peer = peers.setdefault(addr, _ControlPeerState())
                    peer.pending.append(
                        _PendingControlRequest(payload, future, deadline)
                    )
                    peers.move_to_end(addr)

                if stop_requested:
                    break

                now = time.monotonic()
                for addr, peer in list(peers.items()):
                    if peer.pending:
                        remaining_pending: deque[_PendingControlRequest] = deque()
                        for queued in peer.pending:
                            if queued.future.cancelled():
                                continue
                            if queued.deadline <= now:
                                set_exception(
                                    queued.future, zmq.ZMQError(errno.ETIMEDOUT)
                                )
                                continue
                            remaining_pending.append(queued)
                        peer.pending = remaining_pending

                    if peer.active is not None:
                        if peer.active.future.cancelled():
                            close_connection(addr, peer)
                        elif peer.active.deadline <= now:
                            close_connection(
                                addr,
                                peer,
                                zmq.ZMQError(errno.ETIMEDOUT),
                                invalidate_topology=True,
                            )

                    if peer.active is not None or not peer.pending:
                        continue

                    if peer.socket is None:
                        if connection_count >= max_connections and not (
                            evict_idle_connection(addr)
                        ):
                            continue
                        try:
                            open_connection(addr, peer)
                        except Exception as exc:
                            queued = peer.pending.popleft()
                            set_exception(queued.future, exc)
                            continue

                    queued = peer.pending[0]
                    try:
                        assert peer.socket is not None
                        peer.socket.send_json(queued.payload)
                        poller.register(peer.socket, zmq.POLLIN)
                    except Exception as exc:
                        peer.pending.popleft()
                        set_exception(queued.future, exc)
                        close_connection(addr, peer, invalidate_topology=True)
                        continue
                    peer.pending.popleft()
                    peer.active = queued

                for addr, peer in list(peers.items()):
                    if peer.socket is None and peer.active is None and not peer.pending:
                        del peers[addr]

                deadlines = [
                    call.deadline
                    for peer in peers.values()
                    for call in ([peer.active] if peer.active is not None else [])
                ]
                deadlines.extend(
                    call.deadline for peer in peers.values() for call in peer.pending
                )
                timeout_ms: int | None = None
                if deadlines:
                    until_deadline_ms = math.ceil(
                        (min(deadlines) - time.monotonic()) * 1000
                    )
                    timeout_ms = max(
                        0, min(_CONTROL_POLL_INTERVAL_MS, until_deadline_ms)
                    )
                events = dict(poller.poll(timeout=timeout_ms))
                if events.pop(wake_fd, 0) & zmq.POLLIN:
                    with contextlib.suppress(BlockingIOError):
                        self._wake_r.recv(4096)

                # A reply is authoritative if both it and a disconnect
                # notification become ready in the same poll cycle.
                for event_socket, flags in events.items():
                    if event_socket is None or not flags & zmq.POLLIN:
                        continue
                    reply_addr = socket_to_peer.get(event_socket)
                    if reply_addr is None:
                        continue
                    reply_peer = peers.get(reply_addr)
                    if reply_peer is None or reply_peer.active is None:
                        continue
                    reply_socket = reply_peer.socket
                    if reply_socket is None or reply_socket is not event_socket:
                        continue
                    try:
                        response = reply_socket.recv_json(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        continue
                    except Exception as exc:
                        close_connection(
                            reply_addr, reply_peer, exc, invalidate_topology=True
                        )
                        continue

                    with contextlib.suppress(Exception):
                        poller.unregister(reply_socket)
                    active, reply_peer.active = reply_peer.active, None
                    if isinstance(response, dict):
                        set_result(active.future, response)
                        peers.move_to_end(reply_addr)
                    else:
                        set_exception(
                            active.future,
                            TypeError("EC Mooncake control response must be a dict"),
                        )
                        close_connection(
                            reply_addr, reply_peer, invalidate_topology=True
                        )

                for event_monitor, flags in events.items():
                    if event_monitor is None or not flags & zmq.POLLIN:
                        continue
                    monitor_addr = monitor_to_peer.get(event_monitor)
                    if monitor_addr is None:
                        continue
                    monitor_peer = peers.get(monitor_addr)
                    if monitor_peer is None:
                        continue
                    peer_monitor = monitor_peer.monitor
                    if peer_monitor is None or peer_monitor is not event_monitor:
                        continue
                    while True:
                        try:
                            event = recv_monitor_message(
                                peer_monitor, flags=zmq.NOBLOCK
                            )
                        except zmq.Again:
                            break
                        except Exception:
                            logger.warning(
                                "EC Mooncake control monitor failed for %s",
                                monitor_addr,
                                exc_info=True,
                            )
                            close_connection(
                                monitor_addr,
                                monitor_peer,
                                zmq.ZMQError(errno.ECONNRESET),
                                invalidate_topology=True,
                            )
                            break
                        if event["event"] == zmq.EVENT_DISCONNECTED:
                            close_connection(
                                monitor_addr,
                                monitor_peer,
                                zmq.ZMQError(errno.ECONNRESET),
                                invalidate_topology=True,
                            )
                            break
        except Exception as exc:
            terminal_error = exc
            if self._ready.is_set():
                logger.exception("EC Mooncake control client I/O thread failed")
            else:
                self._startup_error = exc
        finally:
            with self._lifecycle_lock:
                self._closed = True
                for sock in (self._wake_r, self._wake_w):
                    with contextlib.suppress(OSError):
                        sock.close()
            if terminal_error is None:
                terminal_error = RuntimeError("EC Mooncake control client is closed")
            for addr, peer in list(peers.items()):
                close_connection(addr, peer, terminal_error)
                while peer.pending:
                    set_exception(peer.pending.popleft().future, terminal_error)
            while True:
                try:
                    item = self._requests.get_nowait()
                except queue.Empty:
                    break
                if item is not None:
                    set_exception(item[2], terminal_error)
            if context is not None:
                with contextlib.suppress(Exception):
                    context.destroy(linger=0)
            self._ready.set()

    def _signal_wake_locked(self) -> None:
        with contextlib.suppress(BlockingIOError):
            self._wake_w.send(b"\x01")

    def request(
        self,
        addr: str,
        payload: ControlRequest,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        effective_timeout_s = self._timeout_ms / 1000
        if timeout_s is not None:
            effective_timeout_s = min(effective_timeout_s, timeout_s)
        if effective_timeout_s <= 0:
            raise zmq.ZMQError(errno.ETIMEDOUT)
        future: Future[ControlResponse] = Future()
        deadline = time.monotonic() + effective_timeout_s
        with self._lifecycle_lock:
            if self._closed or not self._thread.is_alive():
                raise RuntimeError("EC Mooncake control client is closed")
            self._requests.put((addr, payload, future, deadline))
            self._signal_wake_locked()
        wait_timeout = (
            max(0.0, deadline - time.monotonic())
            if timeout_s is not None
            else effective_timeout_s + _REQUEST_WAIT_GRACE_SECONDS
        )
        try:
            response = future.result(timeout=wait_timeout)
        except TimeoutError as exc:
            future.cancel()
            raise zmq.ZMQError(errno.ETIMEDOUT) from exc
        if not response.get("ok"):
            raise ControlRequestError(
                response.get("error", "EC control request failed"),
                retryable=bool(response.get("retryable", False)),
            )
        return response.get("result")

    def _invalidate_topology(self, addr: str) -> None:
        with self._topologies_lock:
            affected = {
                base_addr
                for base_addr, shards in self._topologies.items()
                if base_addr == addr or addr in shards
            }
            for base_addr in affected:
                del self._topologies[base_addr]
            if self._active_discoveries:
                self._topology_sequence += 1
                self._endpoint_invalidations[addr] = self._topology_sequence
                self._endpoint_invalidations.move_to_end(addr)

    def discover_shards(
        self,
        base_addr: str,
        *,
        timeout_s: float | None = None,
    ) -> list[str] | None:
        with self._topologies_lock:
            shards = self._topologies.get(base_addr)
            if shards is not None:
                self._topologies.move_to_end(base_addr)
                return list(shards)
            self._topology_sequence += 1
            started = self._topology_sequence
            self._active_discoveries.add(started)

        discovered_shards: tuple[str, ...] | None = None
        try:
            reply = self.request(base_addr, {"op": "peers"}, timeout_s=timeout_s)
            ports = reply.get("ports") if isinstance(reply, dict) else None
            if not isinstance(ports, list) or not ports:
                raise ValueError("invalid or empty peer list")
            prefix = base_addr.rsplit(":", 1)[0]
            discovered_shards = tuple(f"{prefix}:{int(port)}" for port in ports)
        except Exception:
            logger.warning(
                "EC Mooncake consumer at %s did not report its shards",
                base_addr,
                exc_info=True,
            )

        with self._topologies_lock:
            result = None
            if discovered_shards is not None and all(
                self._endpoint_invalidations.get(endpoint, 0) < started
                for endpoint in (base_addr, *discovered_shards)
            ):
                cached_shards = self._topologies.get(base_addr)
                if cached_shards is not None:
                    self._topologies.move_to_end(base_addr)
                    result = list(cached_shards)
                else:
                    self._topologies[base_addr] = discovered_shards
                    while len(self._topologies) > _MAX_CACHED_TOPOLOGIES:
                        self._topologies.popitem(last=False)
                    result = list(discovered_shards)

            self._active_discoveries.remove(started)
            oldest = min(self._active_discoveries, default=self._topology_sequence + 1)
            # Earlier invalidations cannot affect any remaining discovery.
            while self._endpoint_invalidations:
                if next(iter(self._endpoint_invalidations.values())) >= oldest:
                    break
                self._endpoint_invalidations.popitem(last=False)
            return result

    def close(self) -> None:
        with self._lifecycle_lock:
            if not self._closed:
                self._closed = True
                self._requests.put(None)
                self._signal_wake_locked()
        if threading.current_thread() is not self._thread:
            self._thread.join()


def make_cancel_request(
    transfer_id: str,
    reservation_id: str = "",
    *,
    abandon: bool = False,
    refresh: bool = False,
) -> ControlRequest:
    request: ControlRequest = {
        "op": "cancel",
        "transfer_id": transfer_id,
        "reservation_id": reservation_id,
    }
    if abandon:
        request["abandon"] = True
    if refresh:
        request["refresh"] = True
    return request


class EventInbox:
    """Receive Consumer readiness events without blocking the Scheduler.

    Subscribing needs one blocking control request per shard, so it runs on
    `executor` when one is given: an unreachable Consumer must cost the
    Scheduler nothing, not one control timeout per drain.
    """

    def __init__(self, client: ControlClient, executor: Executor | None = None) -> None:
        self._client = client
        self._executor = executor
        self._discovery: Future[list[str] | None] | None = None
        self._context: zmq.Context | None = None
        self._socket: zmq.Socket | None = None
        self._closed = False
        self.shard_count = 1

    def _endpoints(self, base_addr: str) -> list[str] | None:
        """Ask every shard where it publishes readiness events.

        Blocking: called on `self._executor` unless there is none.
        """
        shards = self._client.discover_shards(base_addr)
        if shards is None:
            return None
        endpoints = []
        for addr in shards:
            try:
                event_port = self._client.request(addr, {"op": "event_port"})
                address, _ = addr.rsplit(":", 1)
                endpoints.append(f"{address}:{int(event_port)}")
            except Exception:
                logger.warning(
                    "EC Mooncake could not subscribe to the event channel of "
                    "consumer shard %s; retrying the complete topology later.",
                    addr,
                )
                return None
        return endpoints

    def _connect(self, base_addr: str) -> None:
        if self._socket is not None or self._closed:
            return
        if self._executor is None:
            self._install(self._endpoints(base_addr))
            return
        if self._discovery is None:
            self._discovery = self._executor.submit(self._endpoints, base_addr)
            return
        if not self._discovery.done():
            return
        discovery, self._discovery = self._discovery, None
        try:
            self._install(discovery.result())
        except Exception:
            logger.warning(
                "EC Mooncake event-channel discovery for %s failed; retrying.",
                base_addr,
                exc_info=True,
            )

    def _install(self, endpoints: list[str] | None) -> None:
        """Adopt a discovered topology.

        Runs on the caller's thread so the socket is only ever touched there.
        """
        if not endpoints or self._closed:
            return
        context = zmq.Context()
        socket = context.socket(zmq.PULL)
        socket.setsockopt(zmq.IPV6, 1)
        for endpoint in endpoints:
            socket.connect(endpoint)
        self._context = context
        self._socket = socket
        self.shard_count = len(endpoints)

    def drain(self, base_addr: str) -> list[dict[str, Any]]:
        self._connect(base_addr)
        if self._socket is None:
            return []
        events = []
        while True:
            try:
                events.append(self._socket.recv_json(flags=zmq.DONTWAIT))
            except zmq.Again:
                return events
            except zmq.ZMQError:
                logger.warning("EC Mooncake event channel failed", exc_info=True)
                return events
            except (ValueError, UnicodeError):
                # The event channel is a plain PULL socket: an undecodable
                # frame must cost one frame, not the engine.
                logger.warning(
                    "Discarding an undecodable EC Mooncake event.", exc_info=True
                )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._discovery is not None:
            self._discovery.cancel()
            self._discovery = None
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None
        if self._context is not None:
            self._context.term()


class ConsumerControlServer:
    """Expose Consumer reservations and readiness events over ZMQ.

    One server runs on every receiving TP rank.  The REP channel handles
    reservation operations, while a PUSH channel publishes newly ready items
    to the Scheduler.
    """

    def __init__(
        self,
        host: str,
        port: int,
        reserve: Callable[[dict[str, Any]], dict[str, Any]],
        status: Callable[[str], dict[str, Any] | None],
        complete: Callable[[str, str], tuple[bool, bool]],
        cancel: Callable[[str, str, bool, bool], bool | Literal["ready"]],
        reap: Callable[[], int],
        peer_ports: list[int] | None = None,
        device: torch.device | None = None,
        drain_events: Callable[[], list[Any]] = lambda: [],
    ) -> None:
        self.host = host
        self.port = port
        self.peer_ports = peer_ports or [port]
        self._device = device
        self.event_port: int | None = None
        self._reserve = reserve
        self._status = status
        self._complete = complete
        self._cancel = cancel
        self._reap = reap
        self._drain_events = drain_events
        self._stop = threading.Event()
        self._started = threading.Event()
        self._thread: threading.Thread | None = None
        self._startup_error: Exception | None = None

    def start(self) -> None:
        def loop() -> None:
            if self._device is not None and self._device.type == "cuda":
                torch.accelerator.set_device_index(self._device.index or 0)
            context = zmq.Context()
            socket = context.socket(zmq.REP)
            event_socket = context.socket(zmq.PUSH)
            socket.setsockopt(zmq.IPV6, 1)
            event_socket.setsockopt(zmq.IPV6, 1)
            pending_events: deque[dict[str, Any]] = deque()

            def queue_event(event: dict[str, Any]) -> None:
                event["shard"] = self.port
                if len(pending_events) >= _MAX_PENDING_EVENTS:
                    dropped = pending_events.popleft()
                    logger.warning(
                        "EC Mooncake event backlog full on port %d; dropping "
                        "readiness for transfer_id=%s",
                        self.port,
                        dropped.get("transfer_id"),
                    )
                pending_events.append(event)

            def queue_ready(transfer_id: str) -> None:
                status = self._status(transfer_id)
                if status is not None:
                    queue_event({"transfer_id": transfer_id, **status})

            def queue_failed(
                transfer_id: str, mm_hash: str = "", error: str = ""
            ) -> None:
                queue_event(
                    {
                        "transfer_id": transfer_id,
                        "mm_hash": mm_hash,
                        "ready": False,
                        "failed": True,
                        "error": error,
                    }
                )

            def flush_reservation_events() -> None:
                for event in self._drain_events():
                    if event.ready:
                        queue_ready(event.transfer_id)
                    else:
                        queue_failed(
                            event.transfer_id,
                            event.mm_hash,
                            event.error,
                        )

            last_reap_at = time.monotonic()
            socket.setsockopt(zmq.RCVTIMEO, 100)
            try:
                socket.bind(make_zmq_path("tcp", self.host, self.port))
                event_socket.bind(make_zmq_path("tcp", self.host, 0))
                self.event_port = int(
                    event_socket.getsockopt(zmq.LAST_ENDPOINT)
                    .decode()
                    .rsplit(":", 1)[1]
                )
            except Exception as e:
                self._startup_error = e
                self._started.set()
                socket.close(linger=0)
                event_socket.close(linger=0)
                context.term()
                return
            self._started.set()
            try:
                while not self._stop.is_set():
                    while pending_events:
                        try:
                            event_socket.send_json(
                                pending_events[0], flags=zmq.DONTWAIT
                            )
                        except zmq.Again:
                            break
                        pending_events.popleft()
                    now = time.monotonic()
                    if now - last_reap_at >= _RESERVATION_REAP_INTERVAL_SECONDS:
                        self._reap()
                        flush_reservation_events()
                        last_reap_at = now
                    try:
                        request = socket.recv_json()
                    except zmq.Again:
                        continue
                    except Exception:
                        # The frame arrived but did not decode. REP still owes a
                        # reply, so answer before returning to the loop.
                        logger.exception(
                            "EC Mooncake control channel on port %d received an "
                            "undecodable request",
                            self.port,
                        )
                        socket.send_json(
                            {"ok": False, "error": "malformed control request"}
                        )
                        continue
                    try:
                        op = request.get("op")
                        result: Any = None
                        if op in ("reserve", "reserve_batch"):
                            items = (
                                request["items"] if op == "reserve_batch" else [request]
                            )
                            results = []
                            for item in items:
                                try:
                                    reserved = self._reserve(item)
                                    results.append({"ok": True, "result": reserved})
                                    if reserved.get("ready"):
                                        queue_ready(str(item["transfer_id"]))
                                except Exception as exc:
                                    retryable = isinstance(exc, ConsumerPoolFullError)
                                    results.append(
                                        {
                                            "ok": False,
                                            "error": str(exc),
                                            "retryable": retryable,
                                        }
                                    )
                                    if (
                                        not retryable
                                        and isinstance(item, dict)
                                        and item.get("transfer_id")
                                    ):
                                        transfer_id = str(item["transfer_id"])
                                        # Guard against a conflicting duplicate
                                        # reserve poisoning an active transfer.
                                        if self._status(transfer_id) is None:
                                            raw_hash = item.get("mm_hash")
                                            queue_failed(
                                                transfer_id,
                                                ""
                                                if raw_hash is None
                                                else str(raw_hash),
                                                str(exc),
                                            )
                            if op == "reserve_batch":
                                result = {"items": results}
                            elif not results[0]["ok"]:
                                socket.send_json(
                                    {
                                        "ok": False,
                                        "error": results[0]["error"],
                                        "retryable": bool(
                                            results[0].get("retryable", False)
                                        ),
                                    }
                                )
                                continue
                            else:
                                result = results[0]["result"]
                        elif op == "status":
                            result = self._status(str(request["transfer_id"]))
                        elif op == "event_port":
                            result = self.event_port
                        elif op == "peers":
                            result = {"ports": self.peer_ports}
                        elif op in ("complete", "complete_batch"):
                            items = (
                                request["items"]
                                if op == "complete_batch"
                                else [request]
                            )
                            completions = []
                            for item in items:
                                transfer_id = str(item["transfer_id"])
                                accepted, became_ready = self._complete(
                                    transfer_id, str(item["reservation_id"])
                                )
                                flush_reservation_events()
                                completions.append(
                                    {
                                        "completed": accepted,
                                        "became_ready": became_ready,
                                    }
                                )
                                if not became_ready:
                                    continue
                                queue_ready(transfer_id)
                            result = (
                                {"items": completions}
                                if op == "complete_batch"
                                else completions[0]
                            )
                        elif op == "cancel":
                            outcome = self._cancel(
                                str(request["transfer_id"]),
                                str(request.get("reservation_id", "")),
                                bool(request.get("abandon", False)),
                                bool(request.get("refresh", False)),
                            )
                            result = {"cancelled": outcome is True}
                            if outcome == "ready":
                                result["ready"] = True
                            flush_reservation_events()
                        elif op == "fail":
                            transfer_id = str(request["transfer_id"])
                            if self._status(transfer_id) is None:
                                raw_hash = request.get("mm_hash")
                                queue_failed(
                                    transfer_id,
                                    "" if raw_hash is None else str(raw_hash),
                                    str(request.get("error", "EC push failed")),
                                )
                            result = {"failed": True}
                        else:
                            raise ValueError(f"unknown control op: {op!r}")
                        socket.send_json({"ok": True, "result": result})
                    except Exception as e:
                        socket.send_json({"ok": False, "error": str(e)})
            except Exception:
                # `finally` closes the sockets and the thread ends, so without
                # this every later reserve against this shard would surface
                # only as a control timeout with nothing to attribute it to.
                logger.exception(
                    "EC Mooncake control channel on port %d stopped serving",
                    self.port,
                )
                raise
            finally:
                socket.close(linger=0)
                event_socket.close(linger=0)
                context.term()

        self._thread = threading.Thread(
            target=loop, name="ec-mooncake-control", daemon=True
        )
        self._thread.start()
        if not self._started.wait(timeout=5):
            raise RuntimeError("EC Mooncake control channel failed to start")
        if self._startup_error is not None:
            raise RuntimeError("EC Mooncake control channel failed to bind") from (
                self._startup_error
            )
        logger.info(
            "EC Mooncake control channel listening on tcp://%s:%d (events tcp://%s:%d)",
            self.host,
            self.port,
            self.host,
            self.event_port,
        )

    def close(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        self._thread = None
