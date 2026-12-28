# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runs an OffloadingManager in a child process.

The client is the only caller of the manager. One ordered channel carries the
calls, and the child serves them one at a time, so the manager sees the calls in
the order they were submitted and the replies come back in the same order.
"""

import inspect
import multiprocessing
import os
import signal
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future
from contextlib import ExitStack, suppress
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
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

if TYPE_CHECKING:
    from vllm.config.logging import LoggingConfig

logger = init_logger(__name__)

_P = ParamSpec("_P")
_R = TypeVar("_R")
_ManagerT = TypeVar("_ManagerT", bound=OffloadingManager)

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
# Sent in place of a method name to end the child.
_STOP = b"stop"

# The interface leaves the spec class open, but a decoder has to know it.
_RESULT_TYPES: dict[str, Any] = {
    "prepare_load": CPULoadStoreSpec,
    "prepare_store": PrepareStoreOutput[CPULoadStoreSpec] | None,
}


class ManagerProcessError(RuntimeError):
    """The manager process failed, so the state of its cache is unknown."""


class ManagerProcessLostError(ManagerProcessError):
    """The manager process exited or stopped answering."""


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
    methods = {
        name: method
        for name, method in inspect.getmembers(OffloadingManager, inspect.isfunction)
        if not name.startswith("_") and name != "shutdown"
    }
    methods["get_load_spec"] = CPUOffloadingManager.get_load_spec
    return {name: _MethodCodec(name, method) for name, method in methods.items()}


class ManagerProcessClient:
    """Starts a manager in a child process and calls it without waiting.

    Every method must be called from one thread. Only startup, wait() and
    shutdown() block.
    """

    def __init__(self, make_manager: Callable[[], OffloadingManager]):
        """Start the child and wait until it has built the manager.

        Args:
            make_manager: builds the manager in the child, so it must be picklable.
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
        self._error: ManagerProcessError | None = None
        self._shutdown_started = False

        address = get_open_zmq_ipc_path()
        # Spawned, so that the child holds no device state, locks or memory of
        # this process.
        self._process: BaseProcess = multiprocessing.get_context("spawn").Process(
            target=_run_manager,
            name=_PROCESS_NAME,
            args=(address, make_manager, get_logging_config()),
            daemon=True,
        )
        self._zmq_context = zmq.Context()
        try:
            self._socket: zmq.Socket = make_zmq_socket(
                self._zmq_context, address, zmq.DEALER, bind=True, linger=0
            )
            try:
                self._process.start()
                self._wait_until_ready()
            finally:
                # ZMQ leaves the file behind, and only the child connects to it.
                with suppress(FileNotFoundError):
                    os.unlink(address.removeprefix("ipc://"))
            # Run before multiprocessing tries to terminate and join daemons.
            # The child ignores SIGTERM so the engine can drain requests.
            self._finalizer = Finalize(None, self.shutdown, exitpriority=0)
        except BaseException:
            self._stop_process(timeout=0)
            raise

    def _wait_until_ready(self) -> None:
        poller = zmq.Poller()
        poller.register(self._socket, zmq.POLLIN)
        poller.register(self._process.sentinel, zmq.POLLIN)
        ready = dict(poller.poll(_STARTUP_TIMEOUT_S * 1000))
        if self._socket in ready:
            self._receive()
        elif ready:
            self._lose(f"exited with code {self._process.exitcode} during startup")
        else:
            self._lose(f"did not start within {_STARTUP_TIMEOUT_S:.0f} seconds")

    def submit(
        self,
        method: Callable[Concatenate[_ManagerT, _P], _R],
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> Future[_R]:
        """Send a call of a manager method to the child.

        The arguments are copied before this returns. The child holds the
        manager's lock for each call on its own, not across calls.

        Returns:
            A non-cancellable future. Call poll() to make progress. At capacity,
            submit() can also complete the oldest call before sending this one.

        Raises:
            ManagerProcessError: the child failed or was shut down.

        """
        self._raise_if_ended()
        if len(self._calls) >= _MAX_CALLS:
            # A burst of submissions may span many replies between polls.
            self._receive_available(1)
            self._raise_if_ended()
            if len(self._calls) >= _MAX_CALLS:
                self._lose(f"reached the limit of {_MAX_CALLS} pending calls")
        assert inspect.isfunction(method)
        name = method.__name__
        codec = self._codecs[name]
        bound = codec.signature.bind(None, *args, **kwargs)
        bound.apply_defaults()
        _, *arguments = bound.arguments.values()
        message = [name.encode(), *self._encoder.encode(arguments)]
        try:
            self._socket.send_multipart(message, zmq.NOBLOCK)
        except zmq.Again:
            # A DEALER socket has no send limit here, so the child is gone.
            self._lose(f"closed its connection, exit code {self._process.exitcode}")
        future: Future[_R] = Future()
        future.set_running_or_notify_cancel()
        if not self._calls:
            self._waiting_since = time.monotonic()
        self._calls.append((codec, future))
        return future

    def try_submit(
        self,
        method: Callable[Concatenate[_ManagerT, _P], _R],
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
        self._receive_available(len(self._calls))
        if self._shutdown_started:
            return
        if not self._process.is_alive():
            self._lose(f"exited with code {self._process.exitcode}")
        if self._calls and time.monotonic() - self._waiting_since > _REPLY_TIMEOUT_S:
            self._lose(f"did not answer a call within {_REPLY_TIMEOUT_S:.0f} seconds")

    def wait(self, answer: Future[_R]) -> _R:
        """Wait for an answer during startup, before the scheduler steps."""
        self.poll()
        while not answer.done():
            self._socket.poll(100)
            self.poll()
        return answer.result()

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
            raise type(self._error)(*self._error.args)

    def _end(self, error: ManagerProcessError) -> None:
        self._error = error
        # A callback calling try_submit() must see the error even at capacity.
        calls, self._calls = self._calls, deque()
        for _, future in calls:
            future.set_exception(type(error)(*error.args))

    def _fail(self, reason: str) -> NoReturn:
        message = f"The offloading manager process {reason}"
        self._end(ManagerProcessError(message))
        raise ManagerProcessError(message)

    def _lose(self, reason: str) -> NoReturn:
        # A stuck child must not keep accessing the cache after fallback.
        if self._process.is_alive():
            self._process.kill()
        message = f"The offloading manager process {reason}"
        self._end(ManagerProcessLostError(message))
        raise ManagerProcessLostError(message)

    def shutdown(self) -> None:
        """Fail pending futures and give the child time to finish calls and exit."""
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
                self._end(
                    ManagerProcessError("The offloading manager process was shut down")
                )
        finally:
            exitcode = self._stop_process(_SHUTDOWN_TIMEOUT_S)
        if exitcode and not failed:
            logger.warning(
                "The offloading manager process exited with code %d during shutdown",
                exitcode,
            )

    def _stop_process(self, timeout: float) -> int | None:
        exitcode = None
        if self._process.pid is not None:
            self._process.join(timeout)
            exitcode = self._process.exitcode
            if exitcode is None:
                if timeout:
                    logger.warning(
                        "The offloading manager process did not shut down within "
                        "%.0f seconds; killing it",
                        timeout,
                    )
                self._process.kill()
                self._process.join()
            self._process.close()
        self._zmq_context.destroy()
        return exitcode


def _exit_after_parent(parent: BaseProcess) -> None:
    parent.join()
    # The call loop watches the same sentinel but may be stuck in a manager call.
    time.sleep(_SHUTDOWN_TIMEOUT_S)
    os._exit(1)


def _receive_calls(
    socket: zmq.Socket, parent_sentinel: int
) -> Generator[tuple[str, list[bytes]]]:
    """Yield each call until the client stops the child or its process is gone."""
    poller = zmq.Poller()
    poller.register(socket, zmq.POLLIN)
    poller.register(parent_sentinel, zmq.POLLIN)
    while parent_sentinel not in dict(poller.poll()):
        name, *arguments = socket.recv_multipart()
        if name == _STOP:
            return
        yield name.decode(), arguments


def _run_manager(
    address: str,
    make_manager: Callable[[], OffloadingManager],
    logging_config: "LoggingConfig | None",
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
        _serve_manager(address, make_manager, parent.sentinel)
    except Exception:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)


def _serve_manager(
    address: str, make_manager: Callable[[], OffloadingManager], parent_sentinel: int
) -> None:
    with (
        zmq.Context() as context,
        make_zmq_socket(context, address, zmq.DEALER, bind=False, linger=0) as socket,
        ExitStack() as cleanup,
    ):
        calls = _receive_calls(socket, parent_sentinel)
        try:
            # A plugin can register the cache policy that the manager uses.
            load_general_plugins()
            manager = make_manager()
            cleanup.callback(manager.shutdown)
            codecs = _make_codecs()
            encoder = _Encoder()
            socket.send(_OK)
            for name, arguments in calls:
                codec = codecs[name]
                values = codec.arguments.decode(arguments)
                with manager.lock:
                    result = getattr(manager, name)(
                        **dict(zip(codec.parameters, values, strict=True))
                    )
                socket.send_multipart([_OK, *encoder.encode(result)])
        except Exception:
            socket.send_multipart([_ERROR, traceback.format_exc().encode()])
            # Exiting now could drop the error before the client reads it.
            for _ in calls:
                pass
