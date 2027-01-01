# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import contextlib
import signal
import socket
import time
from collections.abc import Callable, Generator, MutableSequence
from functools import partial
from typing import Any

import uvicorn
from fastapi import FastAPI

from vllm.engine.protocol import EngineClient
from vllm.entrypoints.common.cli_args import (
    init_parser_plugin,
    resolve_keep_alive_on_engine_death,
    validate_api_server_args,
)
from vllm.entrypoints.common.startup import (
    log_non_default_args,
    log_version_and_model,
)
from vllm.entrypoints.launchers.utils.ssl import SSLCertRefresher
from vllm.logger import init_logger
from vllm.plugins.endpoint_plugins.interface import (
    cancel_endpoint_plugin_startup,
    drain_endpoint_plugins,
)
from vllm.tracing import instrument
from vllm.utils.network_utils import find_process_using_port, is_valid_ipv6_address
from vllm.utils.system_utils import set_ulimit
from vllm.version import __version__ as VLLM_VERSION

from .utils.constants import (
    DISABLED_ROUTE_TAG,
    H11_MAX_HEADER_COUNT_DEFAULT,
    H11_MAX_INCOMPLETE_EVENT_SIZE_DEFAULT,
)

logger = init_logger(__name__)

# A worker with more connections than another leaves a pending connection to
# the less loaded one, rechecking every 1 ms, for up to 5 ms (it may be busy).
_ACCEPT_DEFER_CHECKS = 5
# The load of a worker that is not accepting (also the initial value of the
# shared array), so it is never the least loaded.
_NOT_ACCEPTING = 2**31 - 1
# Teardown time EngineCore gets past the drain deadline, as in the gRPC server.
_ENGINE_TEARDOWN_S = 5.0


class NoSignalServer(uvicorn.Server):
    """Uvicorn server that never installs its own SIGINT/SIGTERM handlers.

    Callers register their own handlers on the event loop for graceful
    shutdown; uvicorn's would race with and override them (see #49668).

    With `peer_loads` (several API workers on one shared socket: a shared
    array with one slot per worker, and this worker's index), each worker
    publishes its number of open connections, and a pending connection is
    accepted by the least loaded worker. The event loop's own server would
    accept every queued connection in whichever worker wakes first.
    """

    def __init__(
        self,
        config: uvicorn.Config,
        peer_loads: tuple[MutableSequence[int], int] | None = None,
    ):
        super().__init__(config)
        self.peer_loads = peer_loads
        self._accept_tasks: set[asyncio.Task] = set()
        self._connecting = 0
        self.shutdown_requested = False
        self.fatal_engine_error: BaseException | None = None
        self.startup_complete = asyncio.Event()
        self.cancel_startup: Callable[[], None] = lambda: None
        self._exit_after_startup = False

    def request_exit(self) -> None:
        """Request HTTP exit once startup can reach Uvicorn's shutdown path."""
        if self.startup_complete.is_set():
            self.should_exit = True
        else:
            self._exit_after_startup = True
            self.cancel_startup()

    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        yield

    def _publish_load(self) -> None:
        assert self.peer_loads is not None
        loads, index = self.peer_loads
        loads[index] = len(self.server_state.connections) + self._connecting

    def _least_loaded(self) -> bool:
        assert self.peer_loads is not None
        loads, index = self.peer_loads
        return loads[index] <= min(loads)

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        try:
            await self._startup(sockets)
        finally:
            self.startup_complete.set()
            if self._exit_after_startup:
                # Older Uvicorn skips shutdown if startup returns with this set.
                asyncio.get_running_loop().call_soon(self.request_exit)

    async def _startup(self, sockets: list[socket.socket] | None) -> None:
        if not (self.peer_loads and sockets):
            return await super().startup(sockets)
        # With no sockets uvicorn starts no asyncio server; _accept serves
        # them with uvicorn's protocol instead.
        await super().startup(sockets=[])
        if not self.started:  # lifespan startup failed (uvicorn < 0.50)
            return
        self._publish_load()
        for sock in sockets:
            sock.listen(self.config.backlog)
            sock.setblocking(False)
            self._track(self._accept(sock))

    def _track(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._accept_tasks.add(task)
        task.add_done_callback(self._accept_tasks.discard)

    async def _accept(self, sock: socket.socket) -> None:
        loop = asyncio.get_running_loop()
        while True:
            await _readable(loop, sock)
            # Connections closed since the last accept; peers refresh likewise.
            self._publish_load()
            for _ in range(_ACCEPT_DEFER_CHECKS):
                if self._least_loaded():
                    break
                await asyncio.sleep(0.001)
            try:
                conn, _ = sock.accept()
            except (BlockingIOError, InterruptedError, ConnectionAbortedError):
                continue  # another worker took it
            except OSError:
                # e.g. EMFILE; asyncio's own server also retries after 1 s.
                logger.exception("Error accepting a connection")
                await asyncio.sleep(1)
                continue
            self._connecting += 1
            self._publish_load()
            # Its own task, so a TLS handshake does not hold up the next accept.
            self._track(self._connect(loop, conn))

    async def _connect(self, loop: asyncio.AbstractEventLoop, conn: socket.socket):
        config = self.config
        try:
            await loop.connect_accepted_socket(
                lambda: config.http_protocol_class(  # type: ignore[call-arg]
                    config=config,
                    server_state=self.server_state,
                    app_state=self.lifespan.state,
                    _loop=loop,
                ),
                conn,
                ssl=config.ssl,
            )
        except asyncio.CancelledError:
            conn.close()
            raise
        except Exception:
            # e.g. a failed TLS handshake
            logger.debug("Accepted connection failed to start", exc_info=True)
            conn.close()
        finally:
            self._connecting -= 1
            self._publish_load()

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        # Before super() closes the listening sockets.
        tasks = list(self._accept_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.peer_loads is not None:
            loads, index = self.peer_loads
            loads[index] = _NOT_ACCEPTING
        await super().shutdown(sockets)


async def _readable(loop: asyncio.AbstractEventLoop, sock: socket.socket) -> None:
    ready: asyncio.Future[None] = loop.create_future()

    def wake() -> None:
        if not ready.done():
            ready.set_result(None)

    loop.add_reader(sock, wake)
    try:
        await ready
    finally:
        loop.remove_reader(sock)


def _fatal_engine_error(server: NoSignalServer) -> BaseException | None:
    """Return the error that caused EngineCore to terminate the HTTP server."""
    return server.fatal_engine_error


async def serve_http(
    app: FastAPI,
    sock: socket.socket | None,
    enable_ssl_refresh: bool = False,
    peer_loads: tuple[MutableSequence[int], int] | None = None,
    **uvicorn_kwargs: Any,
):
    """Start a FastAPI app using Uvicorn, with support for custom Uvicorn config
    options.  Supports http header limits via h11_max_incomplete_event_size and
    h11_max_header_count.
    """
    logger.info("Available routes are:")
    # post endpoints
    for route in app.routes:
        methods = getattr(route, "methods", None)
        path = getattr(route, "path", None)

        if methods is None or path is None:
            continue

        disabled = DISABLED_ROUTE_TAG in getattr(route, "tags", ())
        logger.info(
            "Route: %s, Methods: %s%s",
            path,
            ", ".join(methods),
            " (disabled)" if disabled else "",
        )

    # other endpoints
    for route in app.routes:
        endpoint = getattr(route, "endpoint", None)
        methods = getattr(route, "methods", None)
        path = getattr(route, "path", None)

        if endpoint is None or path is None or methods is not None:
            continue

        logger.info("Route: %s, Endpoint: %s", path, endpoint.__name__)

    # Extract header limit options if present
    h11_max_incomplete_event_size = uvicorn_kwargs.pop(
        "h11_max_incomplete_event_size", None
    )
    h11_max_header_count = uvicorn_kwargs.pop("h11_max_header_count", None)

    # Set safe defaults if not provided
    if h11_max_incomplete_event_size is None:
        h11_max_incomplete_event_size = H11_MAX_INCOMPLETE_EVENT_SIZE_DEFAULT
    if h11_max_header_count is None:
        h11_max_header_count = H11_MAX_HEADER_COUNT_DEFAULT

    config = uvicorn.Config(app, **uvicorn_kwargs)
    # Set header limits
    config.h11_max_incomplete_event_size = h11_max_incomplete_event_size
    config.h11_max_header_count = h11_max_header_count
    config.load()
    server = NoSignalServer(config, peer_loads=peer_loads)
    server.cancel_startup = partial(cancel_endpoint_plugin_startup, app.state)
    app.state.server = server
    app.state.draining = False

    loop = asyncio.get_running_loop()

    shutdown_event = asyncio.Event()

    def request_shutdown() -> None:
        if shutdown_event.is_set():
            return
        logger.info_once("[shutdown] API server: shutdown triggered")
        # Record intentional shutdown before the engine starts stopping.
        server.shutdown_requested = True
        shutdown_event.set()

    app.state.request_shutdown = request_shutdown

    def start_draining() -> None:
        # The multi-API-server launcher sends SIGUSR1 before it stops the
        # engines: their exit is part of the shutdown, not a failure.
        server.shutdown_requested = True
        app.state.draining = True

    engine_client = app.state.engine_client
    keep_alive_on_engine_death = getattr(app.state, "keep_alive_on_engine_death", None)
    if keep_alive_on_engine_death is None:
        # Apps built without init_app_state keep env-only control, like
        # the pre-flag watchdog read.
        keep_alive_on_engine_death = resolve_keep_alive_on_engine_death(False)
    watchdog_task = (
        loop.create_task(
            watchdog_loop(server, engine_client, keep_alive_on_engine_death)
        )
        if engine_client is not None
        else None
    )
    server_task = loop.create_task(server.serve(sockets=[sock] if sock else None))

    ssl_cert_refresher = (
        None
        if not enable_ssl_refresh
        else SSLCertRefresher(
            ssl_context=config.ssl,
            key_path=config.ssl_keyfile,
            cert_path=config.ssl_certfile,
            ca_path=config.ssl_ca_certs,
        )
    )

    async def dummy_shutdown() -> None:
        pass

    async def failed_shutdown(
        error: BaseException, *, shutdown_server: bool = False
    ) -> None:
        if shutdown_server:
            await server.shutdown()
        raise error

    async def handle_shutdown() -> None:
        await shutdown_event.wait()
        app.state.draining = True

        vllm_config = (
            engine_client.vllm_config
            if engine_client is not None
            else getattr(app.state, "vllm_config", None)
        )
        timeout = vllm_config.shutdown_timeout if vllm_config is not None else 0
        # The multi-API-server launcher stops its engines first, then gives this
        # process only a few seconds to exit; leave them to the `stop` hooks.
        skip_drains = (
            vllm_config is not None
            and vllm_config.parallel_config._api_process_count > 1
        )
        # Plugin drains and engine shutdown share one deadline for requests,
        # fixed now so that a late event loop cannot move it.
        deadline = time.monotonic() + timeout
        abort_task = (
            loop.create_task(_abort_at(engine_client, deadline))
            if engine_client is not None and timeout > 0
            else None
        )
        try:
            remaining = (
                timeout
                if skip_drains
                else await drain_endpoint_plugins(app.state, timeout, deadline)
            )

            if engine_client is not None:
                mode = "abort" if remaining == 0 else "drain"

                logger.info(
                    "[shutdown] API server: stopping engine client mode=%s "
                    "timeout=%.1fs",
                    mode,
                    remaining,
                )

                # Requests left at the shutdown deadline are aborted; give EngineCore
                # time to process those aborts and tear down before it is killed.
                engine_timeout = (
                    (remaining + _ENGINE_TEARDOWN_S) if timeout > 0 else timeout
                )
                await loop.run_in_executor(
                    None, partial(engine_client.shutdown, timeout=engine_timeout)
                )
                logger.info_once("[shutdown] API server: engine client stopped")
        finally:
            if abort_task is not None:
                abort_task.cancel()

        server.cancel_startup()
        # Finish binding before requesting exit: older Uvicorn otherwise skips
        # shutdown, and cancelling create_server can orphan its listener.
        await server.startup_complete.wait()
        server.should_exit = True
        logger.info_once("[shutdown] API server: signalling HTTP server shutdown")
        server_task.cancel()
        if watchdog_task is not None:
            watchdog_task.cancel()

    shutdown_task = None
    try:
        loop.add_signal_handler(signal.SIGINT, request_shutdown)
        loop.add_signal_handler(signal.SIGTERM, request_shutdown)
        loop.add_signal_handler(signal.SIGUSR1, start_draining)
        shutdown_task = loop.create_task(handle_shutdown())
        app.state.shutdown_task = shutdown_task

        await server_task
        fatal_error = _fatal_engine_error(server)
        if fatal_error is not None:
            logger.error(
                "[shutdown] API server: EngineCore died unexpectedly; exiting non-zero"
            )
            return failed_shutdown(fatal_error)
        return dummy_shutdown()
    except asyncio.CancelledError:
        port = uvicorn_kwargs["port"]
        process = find_process_using_port(port)
        if process is not None:
            logger.warning(
                "port %s is used by process %s launched with command:\n%s",
                port,
                process,
                " ".join(process.cmdline()),
            )
        logger.info_once("[shutdown] API server: shutting down FastAPI HTTP server")
        fatal_error = _fatal_engine_error(server)
        if fatal_error is not None:
            logger.error(
                "[shutdown] API server: EngineCore died unexpectedly; exiting non-zero"
            )
            return failed_shutdown(fatal_error, shutdown_server=True)
        return server.shutdown()
    finally:
        if shutdown_task is not None:
            shutdown_task.cancel()
        if watchdog_task is not None:
            watchdog_task.cancel()
        if ssl_cert_refresher:
            ssl_cert_refresher.stop()


async def _abort_at(engine_client: EngineClient, deadline: float) -> None:
    """Abort the client's unfinished requests at `deadline`, a
    `time.monotonic()` value, with the error that EngineCore gives requests at
    its own shutdown deadline."""
    from vllm.v1.engine.core import ENGINE_SHUTTING_DOWN_ERROR

    await asyncio.sleep(max(deadline - time.monotonic(), 0))
    logger.info("[shutdown] API server: shutdown timeout expired; aborting requests")
    try:
        await engine_client.abort_all(ENGINE_SHUTTING_DOWN_ERROR.to_exception())
    except Exception:
        logger.exception("[shutdown] API server: failed to abort requests")


async def watchdog_loop(
    server: NoSignalServer, engine: EngineClient, keep_alive_on_engine_death: bool
):
    """# Watchdog task that runs in the background, checking
    # for error state in the engine. Needed to trigger shutdown
    # if an exception arises is StreamingResponse() generator.
    """
    VLLM_WATCHDOG_TIME_S = 5.0
    while True:
        await asyncio.sleep(VLLM_WATCHDOG_TIME_S)
        terminate_if_errored(server, engine, keep_alive_on_engine_death)


def terminate_if_errored(
    server: uvicorn.Server,
    engine: EngineClient,
    keep_alive_on_engine_death: bool = False,
    *,
    error: BaseException | None = None,
):
    """See discussions here on shutting down a uvicorn server
    https://github.com/encode/uvicorn/discussions/1103
    In this case we cannot await the server shutdown here
    because handler must first return to close the connection
    for this request.
    """
    keep_alive = keep_alive_on_engine_death or engine.should_keep_api_server_alive
    if keep_alive or (isinstance(server, NoSignalServer) and server.shutdown_requested):
        return
    if error is None and not (engine.errored and not engine.is_running):
        return

    if isinstance(server, NoSignalServer):
        # Leave exit status during startup to Uvicorn and its lifespan handler.
        if server.started and server.fatal_engine_error is None:
            server.fatal_engine_error = (
                error
                or engine.dead_error
                or RuntimeError("EngineCore died unexpectedly without a recorded error")
            )
        server.request_exit()
    else:
        server.should_exit = True


def create_server_socket(
    addr: tuple[str, int],
    *,
    reuse_port: bool,
) -> socket.socket:
    family = socket.AF_INET
    if is_valid_ipv6_address(addr[0]):
        family = socket.AF_INET6

    sock = socket.socket(family=family, type=socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if reuse_port:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    sock.bind(addr)

    return sock


def create_server_unix_socket(path: str) -> socket.socket:
    sock = socket.socket(family=socket.AF_UNIX, type=socket.SOCK_STREAM)
    sock.bind(path)
    return sock


def prepare_server_args(args):
    """Load parser plugins and validate serving arguments before engine startup."""
    log_version_and_model(logger, VLLM_VERSION, args.model)
    log_non_default_args(args)
    init_parser_plugin(args)
    validate_api_server_args(args)


@instrument(span_name="API server setup")
def setup_server(args, *, reuse_port: bool):
    """Validate API server args and create the server socket."""
    prepare_server_args(args)
    # workaround to make sure that we bind the port before the engine is set up.
    # This avoids race conditions with ray.
    # see https://github.com/vllm-project/vllm/issues/8204
    return bind_server_socket(args, reuse_port=reuse_port)


def bind_server_socket(args, *, reuse_port: bool):
    """Bind after argument validation."""
    if args.uds:
        sock = create_server_unix_socket(args.uds)
    else:
        sock_addr = (args.host or "", args.port)
        sock = create_server_socket(sock_addr, reuse_port=reuse_port)

    # workaround to avoid footguns where uvicorn drops requests with too
    # many concurrent requests active
    set_ulimit()

    if args.uds:
        listen_address = f"unix:{args.uds}"
    else:
        addr, port = sock_addr
        is_ssl = args.ssl_keyfile and args.ssl_certfile
        host_part = f"[{addr}]" if is_valid_ipv6_address(addr) else addr or "0.0.0.0"
        listen_address = f"http{'s' if is_ssl else ''}://{host_part}:{port}"
    return listen_address, sock
