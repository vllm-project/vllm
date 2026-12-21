# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The KV connector channel between the engine core and its workers.

Two socket pairs per worker, each read only by the side that connected it:

- reports (worker -> engine core): each worker binds a ROUTER that sends only
  to the engine core's routing id; the engine core connects a DEALER with that
  id to each worker.
- commands (engine core -> workers): the engine core binds a ROUTER that sends
  only to the workers' routing ids; each worker connects a DEALER with its own
  random routing id.

Peers that connect to a bound socket receive nothing, and no process decodes
data received on a socket it listens on. A sender that finds its peer not yet
connected waits for the peer's first, empty message.
"""

import contextlib
import os
import queue
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import zmq

import vllm.envs as envs
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    Command,
    Report,
    WorkerFailed,
    decode_command,
    decode_report,
    encode,
)
from vllm.utils.network_utils import close_sockets, get_ip, make_zmq_socket
from vllm.v1.utils import get_engine_client_zmq_addr

if TYPE_CHECKING:
    from vllm.v1.executor.abstract import Executor


def _send_mandatory(
    socket: zmq.Socket,
    routing_id: bytes,
    payload: bytes,
    timeout_s: float,
    stop_fd: int | None = None,
    is_stopping: Callable[[], bool] | None = None,
) -> None:
    """Send to `routing_id` on a ROUTER with `ROUTER_MANDATORY`, waiting for
    that peer's first message if it has not connected yet. Messages that
    arrive meanwhile are discarded unread."""
    deadline = time.monotonic() + timeout_s
    poller: zmq.Poller | None = None
    while True:
        try:
            socket.send_multipart([routing_id, payload], copy=False)
            return
        except zmq.ZMQError as e:
            if e.errno != zmq.EHOSTUNREACH:
                raise
        timeout_ms = max(0, int((deadline - time.monotonic()) * 1000))
        if stop_fd is None:
            if not socket.poll(timeout_ms):
                raise TimeoutError(
                    f"KV connector channel peer did not connect within {timeout_s} s "
                    "(VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)"
                )
        else:
            if poller is None:
                poller = zmq.Poller()
                poller.register(socket, zmq.POLLIN)
                poller.register(stop_fd, zmq.POLLIN)
            ready = dict(poller.poll(timeout_ms))
            if stop_fd in ready:
                with contextlib.suppress(BlockingIOError):
                    while os.read(stop_fd, 4096):
                        pass
                if is_stopping is None or is_stopping():
                    raise RuntimeError(
                        "KV connector channel stopped before peer connected"
                    )
                if socket not in ready:
                    continue
            if socket not in ready:
                raise TimeoutError(
                    f"KV connector channel peer did not connect within {timeout_s} s "
                    "(VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)"
                )
        socket.recv_multipart()


def _bind_router(ctx: zmq.Context, local_only: bool) -> tuple[zmq.Socket, str]:
    socket = make_zmq_socket(
        ctx,
        get_engine_client_zmq_addr(local_only, get_ip()),
        zmq.ROUTER,
        bind=True,
        linger=0,
    )
    # Fail instead of dropping messages for a peer that is not connected.
    socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
    return socket, socket.getsockopt(zmq.LAST_ENDPOINT).decode()


class WorkerChannel:
    """Worker end. Created by the startup RPC, then used only by the worker's
    connector thread."""

    def __init__(self, engine_id: bytes, local_only: bool, command_address: str):
        self._ctx = zmq.Context()
        self._engine_id = engine_id
        self._timeout_s = envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
        self._reached = False
        self.reports, self.report_address = _bind_router(self._ctx, local_only)
        # Peers send nothing but the engine core's first message.
        self.reports.setsockopt(zmq.RCVHWM, 1)
        self.routing_id = os.urandom(16)
        self.commands = make_zmq_socket(
            self._ctx,
            command_address,
            zmq.DEALER,
            bind=False,
            identity=self.routing_id,
            linger=0,
        )
        # Tells the engine core that it can send to this routing id.
        self.commands.send(b"")

    def send(
        self,
        report: Report,
        *,
        stop_fd: int | None = None,
        is_stopping: Callable[[], bool] | None = None,
    ) -> None:
        payload = encode(report)
        if not self._reached:
            _send_mandatory(
                self.reports,
                self._engine_id,
                payload,
                self._timeout_s,
                stop_fd=stop_fd,
                is_stopping=is_stopping,
            )
            self._reached = True
            return
        try:
            self.reports.send_multipart([self._engine_id, payload], copy=False)
        except zmq.ZMQError as e:
            if e.errno != zmq.EHOSTUNREACH:
                raise
            raise RuntimeError("KV connector engine core disconnected") from None

    def recv(self) -> Command | None:
        """The next command, if one has arrived."""
        try:
            return decode_command(self.commands.recv(zmq.NOBLOCK))
        except zmq.Again:
            return None

    def close(self, *, flush_reports: bool = False) -> None:
        if flush_reports:
            # Give a terminal WorkerFailed message a short window to flush while
            # closing the command socket immediately so new sends fail fast.
            self.commands.close(linger=0)
            self.reports.close(linger=1000)
        else:
            close_sockets([self.reports, self.commands])
        self._ctx.term()


class EngineChannel:
    """Engine-core end. Commands are sent from the engine thread; a background
    thread receives and queues reports, and can wake the engine thread."""

    @classmethod
    def connect(cls, executor: "Executor") -> "EngineChannel":
        # IPC only if every worker runs on this node, which Ray does not ensure.
        local_only = (
            not executor.uses_ray and executor.parallel_config.nnodes_within_dp == 1
        )
        return cls.open(
            local_only,
            lambda *args: executor.collective_rpc("init_kv_connector_v2", args=args),
        )

    @classmethod
    def open(
        cls,
        local_only: bool,
        init_workers: Callable[[bytes, bool, str], list[tuple[str, bytes]]],
    ) -> "EngineChannel":
        """Bind the command socket, have every worker open its end with
        `init_workers(engine_id, local_only, command_address)`, which returns
        each worker's report address and routing id, and connect to them."""
        engine_id = os.urandom(16)
        ctx = zmq.Context()
        commands, command_address = _bind_router(ctx, local_only)
        try:
            workers = init_workers(engine_id, local_only, command_address)
        except Exception:
            commands.close()
            ctx.term()
            raise
        return cls(ctx, commands, engine_id, workers)

    def __init__(
        self,
        ctx: zmq.Context,
        commands: zmq.Socket,
        engine_id: bytes,
        workers: list[tuple[str, bytes]],
    ):
        self._ctx = ctx
        self._commands = commands
        self._timeout_s = envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
        self.num_workers = len(workers)
        self._worker_ids = [routing_id for _, routing_id in workers]
        # Workers a command has reached: one now unreachable has stopped.
        self._reached = [False] * self.num_workers
        report_sockets = [
            make_zmq_socket(
                ctx, address, zmq.DEALER, bind=False, identity=engine_id, linger=0
            )
            for address, _ in workers
        ]
        for socket in report_sockets:
            # Tells the worker that it can send to the engine core's routing id.
            socket.send(b"")
        self._incoming = queue.SimpleQueue[tuple[int, Report] | Exception]()
        self._wake: Callable[[], None] | None = None
        self._receiver = threading.Thread(
            target=self._receive,
            args=(report_sockets,),
            daemon=True,
            name="KVConnectorChannel",
        )
        self._receiver.start()

    def wake_on_report(self, wake: Callable[[], None]) -> bool:
        """Have the receiver thread call `wake` once the next report arrives.
        Returns False if a report is already queued (`wake` may still run)."""
        self._wake = wake
        if not self._incoming.empty():
            self._wake = None
            return False
        return True

    def _call_wake(self) -> None:
        if (wake := self._wake) is not None:
            self._wake = None
            wake()

    def _receive(self, sockets: list[zmq.Socket]) -> None:
        poller = zmq.Poller()
        rank_of: dict[zmq.Socket, int] = {}
        monitor_rank: dict[zmq.Socket, int] = {}
        monitors: list[zmq.Socket] = []
        try:
            for rank, socket in enumerate(sockets):
                poller.register(socket, zmq.POLLIN)
                rank_of[socket] = rank
                monitor = socket.get_monitor_socket(zmq.EVENT_DISCONNECTED)
                poller.register(monitor, zmq.POLLIN)
                monitor_rank[monitor] = rank
                monitors.append(monitor)
            while True:
                ready = [socket for socket, _ in poller.poll()]
                # Drain all queued reports before disconnect monitors so a
                # terminal WorkerFailed frame is always queued ahead of peer
                # disconnect even when multiple frames arrive together.
                for socket in ready:
                    if (rank := rank_of.get(socket)) is not None:
                        while True:
                            try:
                                frame = socket.recv(zmq.NOBLOCK)
                            except zmq.Again:
                                break
                            self._incoming.put((rank, decode_report(frame)))
                for socket in ready:
                    if (rank := monitor_rank.get(socket)) is not None:
                        socket.recv_multipart()
                        poller.unregister(socket)
                        self._incoming.put(
                            RuntimeError(
                                f"KV connector worker {rank} channel disconnected"
                            )
                        )
                self._call_wake()
        except zmq.ContextTerminated:
            pass
        except Exception as e:
            # Raised on the engine thread at the next take().
            self._incoming.put(e)
            self._call_wake()
        finally:
            for socket in sockets:
                with contextlib.suppress(Exception):
                    socket.disable_monitor()
            close_sockets(monitors)
            close_sockets(sockets)

    def take(self) -> list[tuple[int, Report]]:
        """The reports received so far, as (worker rank, report)."""
        if self._incoming.empty():
            return []
        reports: list[tuple[int, Report]] = []
        while True:
            try:
                item = self._incoming.get_nowait()
            except queue.Empty:
                return reports
            if isinstance(item, Exception):
                # Keep the error for subsequent calls, but deliver any earlier
                # reports (such as WorkerFailed) before raising the disconnect.
                self._incoming.put(item)
                if reports:
                    return reports
                raise RuntimeError("The KV connector channel stopped") from item
            reports.append(item)

    def send(self, command: Command, rank: int | None = None) -> None:
        """Send `command` to worker `rank`, or to every worker."""
        payload = encode(command)
        for r in range(self.num_workers) if rank is None else (rank,):
            routing_id = self._worker_ids[r]
            if not self._reached[r]:
                _send_mandatory(self._commands, routing_id, payload, self._timeout_s)
                self._reached[r] = True
                continue
            try:
                self._commands.send_multipart([routing_id, payload], copy=False)
            except zmq.ZMQError as e:
                if e.errno != zmq.EHOSTUNREACH:
                    raise
                raise self._stopped(r) from None

    def _stopped(self, rank: int) -> RuntimeError:
        """The error for worker `rank`'s end having closed, with the failures
        workers reported."""
        failures: list[str] = []
        deferred_errors: list[Exception] = []
        while True:
            try:
                item = self._incoming.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, Exception):
                deferred_errors.append(item)
            else:
                r, report = item
                if isinstance(report, WorkerFailed):
                    failures.append(f"worker {r}: {report.error}")
        for err in deferred_errors:
            self._incoming.put(err)
        return RuntimeError(
            f"KV connector worker {rank} stopped"
            + (f" ({'; '.join(failures)})" if failures else "")
        )

    def close(self) -> None:
        """Stop the receiver thread and close every socket."""
        self._commands.close()
        self._ctx.term()
        self._receiver.join(timeout=5)
