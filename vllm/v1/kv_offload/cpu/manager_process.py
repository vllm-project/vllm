# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runs an OffloadingManager in a child process.

Each client has its own ordered channel. The child serves one call per
ready channel per round. Replies on a channel follow submission order.
"""

import inspect
import multiprocessing
import os
import signal
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from functools import partial
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from multiprocessing.util import Finalize
from types import GenericAlias
from typing import (
    TYPE_CHECKING,
    Any,
    Concatenate,
    NoReturn,
    ParamSpec,
    TypeVar,
    get_type_hints,
)

import zmq
from typing_extensions import override

from vllm.logger import configure_logging, get_logging_config, init_logger
from vllm.plugins import load_general_plugins
from vllm.utils.network_utils import get_open_zmq_ipc_path, make_zmq_socket
from vllm.utils.system_utils import decorate_logs, set_process_title
from vllm.v1.kv_offload.base import OffloadingManager, PrepareStoreOutput
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

if TYPE_CHECKING:
    from vllm.config.logging import LoggingConfig

logger = init_logger(__name__)

_P = ParamSpec("_P")
_R = TypeVar("_R")

_PROCESS_NAME = "OffloadingManager"
# Covers importing vLLM in a new interpreter from a cold file system.
_STARTUP_TIMEOUT_S = 300
# How long pending calls may go without a single reply.
_REPLY_TIMEOUT_S = 60.0
# Leave time for other cleanup within the default 5-second shutdown window.
_SHUTDOWN_TIMEOUT_S = 3.0
# Reserve space above this many pending calls for work that cannot be skipped.
_MAX_OPTIONAL_CALLS = 1024
# Bound the client's queue even when the child stops making progress.
_MAX_CALLS = 65536

# First frame of a message to the client.
_OK = b"ok"
_ERROR = b"error"
# Close this channel after its preceding calls.
_STOP = b"stop"

# The interface leaves the spec class open, but a decoder has to know it.
_RESULT_TYPES: dict[str, Any] = {
    "prepare_load": CPULoadStoreSpec,
    "prepare_store": PrepareStoreOutput[CPULoadStoreSpec] | None,
}


class ManagerProcessError(RuntimeError):
    """The manager process failed, so the state of its cache is unknown."""


class _Encoder(MsgpackEncoder):
    @override
    def enc_hook(self, obj: Any) -> Any:
        # A Sequence argument may be a lazy view that is valid only during the call.
        return list(obj) if isinstance(obj, Sequence) else super().enc_hook(obj)


class _MethodCodec:
    """Message types of one OffloadingManager method, read from its signature."""

    def __init__(self, name: str, method: Callable[..., Any]):
        hints = get_type_hints(method)
        result_type = _RESULT_TYPES.get(name, hints.pop("return"))
        self.signature = inspect.signature(method)
        self.parameters = tuple(hints)
        self.arguments = MsgpackDecoder(GenericAlias(tuple, tuple(hints.values())))
        self.result = MsgpackDecoder(result_type)


def _make_codecs() -> dict[str, _MethodCodec]:
    return {
        name: _MethodCodec(name, method)
        for name, method in inspect.getmembers(OffloadingManager, inspect.isfunction)
        if not name.startswith("_") and name != "shutdown"
    }


@dataclass(frozen=True, slots=True)
class ManagerEndpoint:
    """Pass one endpoint to each scheduler at process creation."""

    address: str
    # EOF signals child exit to all clients. No client consumes the signal.
    monitor: Connection


class SharedManagerProcess:
    """Own a fixed set of manager views in one child, independent of its clients.

    The picklable factory builds one view per endpoint in the child. Pass
    each endpoint to exactly one ManagerProcessClient. The launcher shuts
    down the group after all clients have drained and closed.
    """

    def __init__(
        self,
        num_clients: int,
        make_managers: Callable[[], Sequence[OffloadingManager]],
    ) -> None:
        if num_clients < 1:
            raise ValueError(f"num_clients must be positive, got {num_clients}")
        addresses = [get_open_zmq_ipc_path() for _ in range(num_clients)]
        # The launcher signals group shutdown. Clients only watch for EOF.
        self._monitor, control = multiprocessing.Pipe()
        self.endpoints = tuple(
            ManagerEndpoint(path, self._monitor) for path in addresses
        )
        self._process = _manager_process(addresses, make_managers, control)
        try:
            self._process.start()
        except BaseException:
            self._monitor.close()
            raise
        finally:
            control.close()
        self._finalizer = Finalize(None, self.shutdown, exitpriority=0)

    def shutdown(self) -> None:
        if self._monitor.closed:
            return
        self._finalizer.cancel()
        try:
            with suppress(OSError):
                self._monitor.send_bytes(_STOP)
        finally:
            self._monitor.close()
            _stop_process(self._process, _SHUTDOWN_TIMEOUT_S)


def _single_manager(
    make_manager: Callable[[], OffloadingManager],
) -> list[OffloadingManager]:
    return [make_manager()]


def _manager_process(
    addresses: list[str],
    make_managers: Callable[[], Sequence[OffloadingManager]],
    control: Connection | None = None,
) -> BaseProcess:
    # Spawn so the child inherits no device state, locks or memory.
    return multiprocessing.get_context("spawn").Process(
        target=_run_manager,
        name=_PROCESS_NAME,
        args=(addresses, make_managers, get_logging_config(), control),
        daemon=True,
    )


def _stop_process(process: BaseProcess, timeout: float) -> int | None:
    if process.pid is None:
        return None
    process.join(timeout)
    exitcode = process.exitcode
    if exitcode is None:
        if timeout:
            logger.warning(
                "The offloading manager process did not shut down within "
                "%.0f seconds; killing it",
                timeout,
            )
        process.kill()
        process.join()
    process.close()
    return exitcode


class ManagerProcessClient:
    """Make ordered, nonblocking calls to one manager in a child process.

    Every method must be called from one thread. Only the constructor and
    shutdown() block.
    """

    def __init__(
        self, make_manager: Callable[[], OffloadingManager] | ManagerEndpoint
    ) -> None:
        """Start a private manager from a picklable factory or join a shared one.

        The manager's specs must be CPULoadStoreSpec.
        """
        self._codecs = _make_codecs()
        self._encoder = _Encoder()
        # Calls whose replies the client has not collected, oldest first.
        self._calls: deque[tuple[_MethodCodec, Future[Any]]] = deque()
        self._receiving = False
        # When the oldest of them became the next one to be answered.
        self._waiting_since = 0.0
        # Why no more calls can be made.
        self._error: str | None = None
        self._shutdown_started = False

        self._peer: BaseProcess | ManagerEndpoint
        if isinstance(make_manager, ManagerEndpoint):
            address = make_manager.address
            self._peer = make_manager
            if make_manager.monitor.closed:
                self._fail("has already shut down")
        else:
            address = get_open_zmq_ipc_path()
            self._peer = _manager_process(
                [address], partial(_single_manager, make_manager)
            )
        self._zmq_context = zmq.Context()
        try:
            self._socket: zmq.Socket = make_zmq_socket(
                self._zmq_context, address, zmq.DEALER, bind=True, linger=0
            )
            try:
                if isinstance(self._peer, BaseProcess):
                    self._peer.start()
                self._wait_until_ready()
            finally:
                # ZMQ leaves the file behind, and only the child connects to it.
                with suppress(FileNotFoundError):
                    os.unlink(address.removeprefix("ipc://"))
            # Run before multiprocessing tries to terminate and join daemons.
            # The child ignores SIGTERM so the engine can drain requests.
            self._finalizer = Finalize(None, self.shutdown, exitpriority=0)
        except BaseException:
            if isinstance(self._peer, BaseProcess):
                _stop_process(self._peer, timeout=0)
            self._zmq_context.destroy()
            raise

    def _wait_until_ready(self) -> None:
        poller = zmq.Poller()
        poller.register(self._socket, zmq.POLLIN)
        if isinstance(self._peer, BaseProcess):
            poller.register(self._peer.sentinel, zmq.POLLIN)
        else:
            poller.register(self._peer.monitor.fileno(), zmq.POLLIN)
        ready = dict(poller.poll(_STARTUP_TIMEOUT_S * 1000))
        if self._socket in ready:
            self._receive()
        elif ready:
            if isinstance(self._peer, BaseProcess):
                self._fail(f"exited with code {self._peer.exitcode} during startup")
            self._fail("exited during startup")
        else:
            self._fail(f"did not start within {_STARTUP_TIMEOUT_S:.0f} seconds")

    def submit(
        self,
        method: Callable[Concatenate[OffloadingManager, _P], _R],
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> Future[_R]:
        """Send a call of an OffloadingManager method to the child.

        The arguments are copied before this returns. The child holds the
        manager's lock for each call on its own, not across calls.

        Returns:
            A non-cancellable future. Call poll() to make progress. At capacity,
            submit() can also complete the oldest call before sending this one.

        Raises:
            ManagerProcessError: the child failed or was shut down.
            RuntimeError: an individual client requested a shared cache reset.

        """
        self._raise_if_ended()
        if len(self._calls) >= _MAX_CALLS:
            # A burst of submissions may span many replies between polls.
            self._receive_available(1)
            self._raise_if_ended()
            if len(self._calls) >= _MAX_CALLS:
                self._fail(f"reached the limit of {_MAX_CALLS} pending calls")
        assert inspect.isfunction(method)
        name = method.__name__
        if name == "reset_cache" and isinstance(self._peer, ManagerEndpoint):
            raise RuntimeError("A single client cannot reset a shared CPU cache")
        codec = self._codecs[name]
        bound = codec.signature.bind(None, *args, **kwargs)
        bound.apply_defaults()
        _, *arguments = bound.arguments.values()
        message = [name.encode(), *self._encoder.encode(arguments)]
        try:
            self._socket.send_multipart(message, zmq.NOBLOCK)
        except zmq.Again:
            # A DEALER socket has no send limit here, so the child is gone.
            if isinstance(self._peer, BaseProcess):
                self._fail(f"closed its connection, exit code {self._peer.exitcode}")
            self._fail("closed its connection")
        future: Future[_R] = Future()
        future.set_running_or_notify_cancel()
        if not self._calls:
            self._waiting_since = time.monotonic()
        self._calls.append((codec, future))
        return future

    def try_submit(
        self,
        method: Callable[Concatenate[OffloadingManager, _P], _R],
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> Future[_R] | None:
        """Like submit(), but skip optional work when too many calls are pending."""
        if len(self._calls) >= _MAX_OPTIONAL_CALLS:
            return None
        return self.submit(method, *args, **kwargs)

    def poll(self) -> None:
        """Set the results of the calls the child has answered so far.

        Raises:
            ManagerProcessError: the child failed or was shut down. The calls it
                did not answer get this error too.

        """
        self._raise_if_ended()
        # A peer can fail the shared manager even while this client is idle.
        limit = len(self._calls)
        if not limit and isinstance(self._peer, ManagerEndpoint):
            limit = 1
        self._receive_available(limit)
        if self._shutdown_started:
            return
        if isinstance(self._peer, ManagerEndpoint):
            if self._peer.monitor.closed or self._peer.monitor.poll():
                self._fail("exited while serving shared clients")
        elif not self._peer.is_alive():
            self._fail(f"exited with code {self._peer.exitcode}")
        if self._calls and time.monotonic() - self._waiting_since > _REPLY_TIMEOUT_S:
            self._fail(f"did not answer a call within {_REPLY_TIMEOUT_S:.0f} seconds")

    def _receive_available(self, limit: int) -> None:
        # A done callback can submit work, but must not recursively run callbacks.
        if self._receiving:
            return
        self._receiving = True
        try:
            with suppress(zmq.Again):
                for _ in range(limit):
                    self._receive()
                    if self._shutdown_started:
                        return
                    self._raise_if_ended()
        finally:
            self._receiving = False

    def _receive(self) -> None:
        status, *frames = self._socket.recv_multipart(zmq.NOBLOCK)
        if status == _ERROR:
            self._fail(f"raised an error:\n{frames[0].decode()}")
        # Only the message that the child is ready has no result.
        if frames:
            codec, future = self._calls[0]
            try:
                result = codec.result.decode(frames)
            except Exception as error:
                self._fail(f"sent a reply that cannot be decoded: {error}")
            self._calls.popleft()
            self._waiting_since = time.monotonic()
            future.set_result(result)

    def _raise_if_ended(self) -> None:
        if self._error is not None:
            raise ManagerProcessError(self._error)

    def _end(self, reason: str) -> None:
        self._error = f"The offloading manager process {reason}"
        # A callback calling try_submit() must see the error even at capacity.
        calls, self._calls = self._calls, deque()
        for _, future in calls:
            future.set_exception(ManagerProcessError(self._error))

    def _fail(self, reason: str) -> NoReturn:
        self._end(reason)
        raise ManagerProcessError(self._error)

    def shutdown(self) -> None:
        """Fail pending futures and let the child finish this channel's calls.

        Queue all transfer completions before closing a shared client.
        Closing releases plans but cannot establish that a transfer finished.
        """
        if self._shutdown_started:
            return
        # Completing outstanding futures can call shutdown() again.
        self._shutdown_started = True
        self._finalizer.cancel()
        failed = self._error is not None
        try:
            with suppress(zmq.Again):
                self._socket.send(_STOP, zmq.NOBLOCK)
            if not failed:
                self._end("was shut down")
        finally:
            try:
                if isinstance(self._peer, ManagerEndpoint):
                    self._wait_for_close(self._peer.monitor)
                else:
                    exitcode = _stop_process(self._peer, _SHUTDOWN_TIMEOUT_S)
                    if exitcode and not failed:
                        logger.warning(
                            "The offloading manager process exited with code %d "
                            "during shutdown",
                            exitcode,
                        )
            finally:
                self._zmq_context.destroy()

    def _wait_for_close(self, monitor: Connection) -> None:
        # Linger is zero. Keep this socket open until the peer has processed STOP.
        if monitor.closed:
            return
        poller = zmq.Poller()
        poller.register(self._socket, zmq.POLLIN)
        poller.register(monitor.fileno(), zmq.POLLIN)
        deadline = time.monotonic() + _SHUTDOWN_TIMEOUT_S
        while (remaining := deadline - time.monotonic()) > 0:
            ready = dict(poller.poll(int(remaining * 1000)))
            if self._socket not in ready:
                if ready:
                    return
                break
            status, *frames = self._socket.recv_multipart()
            if status == _STOP:
                return
            if status == _ERROR:
                logger.warning(
                    "Shared manager reported an error: %s", frames[0].decode()
                )
                return
        logger.warning("The shared offloading manager did not acknowledge shutdown")


def _exit_after_parent(parent: BaseProcess) -> None:
    parent.join()
    # The call loop watches the same sentinel but may be stuck in a manager call.
    time.sleep(_SHUTDOWN_TIMEOUT_S)
    os._exit(1)


def _run_manager(
    addresses: list[str],
    make_managers: Callable[[], Sequence[OffloadingManager]],
    logging_config: "LoggingConfig | None",
    control: Connection | None,
) -> None:
    # The engine may still be draining requests after a process group signal.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    parent = multiprocessing.parent_process()
    assert parent is not None
    threading.Thread(target=_exit_after_parent, args=(parent,), daemon=True).start()
    if logging_config is not None:
        configure_logging(logging_config)
    set_process_title(_PROCESS_NAME)
    decorate_logs(_PROCESS_NAME)
    # Interpreter teardown can outlast the shutdown deadline, even on error.
    try:
        _serve_manager(addresses, make_managers, parent.sentinel, control)
    except Exception:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)


def _receive_calls(
    sockets: Sequence[zmq.Socket], parent_sentinel: int, control: Connection | None
) -> Iterator[tuple[zmq.Socket, bytes, list[bytes]]]:
    """Take one call per ready client, leaving the launcher in charge of the group."""
    poller = zmq.Poller()
    poller.register(parent_sentinel, zmq.POLLIN)
    if control is not None:
        poller.register(control.fileno(), zmq.POLLIN)
    for socket in sockets:
        poller.register(socket, zmq.POLLIN)
    while True:
        for channel, _ in poller.poll():
            if not isinstance(channel, zmq.Socket):
                return
            name, *arguments = channel.recv_multipart()
            if name == _STOP:
                if control is None:
                    return
                poller.unregister(channel)
            yield channel, name, arguments


def _serve_manager(
    addresses: list[str],
    make_managers: Callable[[], Sequence[OffloadingManager]],
    parent_sentinel: int,
    control: Connection | None,
) -> None:
    with zmq.Context() as context, ExitStack() as cleanup:
        sockets = [
            cleanup.enter_context(
                make_zmq_socket(context, address, zmq.DEALER, bind=False, linger=0)
            )
            for address in addresses
        ]
        calls = _receive_calls(sockets, parent_sentinel, control)
        active: dict[zmq.Socket, OffloadingManager] = {}
        try:
            load_general_plugins()
            managers = make_managers()
            if len(managers) != len(sockets):
                for manager in managers:
                    cleanup.callback(manager.shutdown)
                raise ValueError(
                    f"Expected {len(sockets)} managers, got {len(managers)}"
                )
            active = dict(zip(sockets, managers, strict=True))
            del managers
            codecs = _make_codecs()
            encoder = _Encoder()
            for socket in sockets:
                socket.send(_OK)
            for socket, name, arguments in calls:
                if name == _STOP:
                    active.pop(socket).shutdown()
                    sockets.remove(socket)
                    socket.send(_STOP)
                    continue
                manager = active[socket]
                method = name.decode()
                codec = codecs[method]
                values = codec.arguments.decode(arguments)
                with manager.lock:
                    result = getattr(manager, method)(
                        **dict(zip(codec.parameters, values, strict=True))
                    )
                socket.send_multipart([_OK, *encoder.encode(result)])
        except Exception:
            # Failure leaves the shared cache in an unknown state. Drain each
            # channel until its client has seen the error or the launcher exits.
            error = traceback.format_exc().encode()
            for socket in sockets:
                socket.send_multipart([_ERROR, error])
            for socket, name, _ in calls:
                if name == _STOP:
                    socket.send(_STOP)
        finally:
            for manager in active.values():
                cleanup.callback(manager.shutdown)
