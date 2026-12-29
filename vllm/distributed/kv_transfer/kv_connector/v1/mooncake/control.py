# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZMQ control-channel, bootstrap, and event-loop helpers for Mooncake P2P."""

import asyncio
import contextlib
import resource
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, Final

import zmq
import zmq.asyncio
from huggingface_hub.utils import httpx

from vllm import envs
from vllm.config import ParallelConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    RegisterWorkerPayload,
)
from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
)
from vllm.logger import init_logger
from vllm.utils.network_utils import make_zmq_path, make_zmq_socket, split_host_port

logger = init_logger(__name__)

_BOOTSTRAP_MAX_ATTEMPTS: Final[int] = 3
# A pull's reply can only arrive on the connection it was sent on: P's ROUTER
# drops replies to a lost connection, and a refused reconnect means nothing
# listens there.
_PULL_LOST_EVENTS: Final[int] = zmq.EVENT_DISCONNECTED | zmq.EVENT_CONNECT_RETRIED
# ZMTP heartbeats also drop the connection to a P worker that stopped
# answering, such as a frozen process or an unreachable host.
_PULL_HEARTBEAT_IVL_MS: Final[int] = 2000
_PULL_HEARTBEAT_TIMEOUT_MS: Final[int] = 10000


class _PeerLostError(RuntimeError):
    """The prefiller's connection disappeared before it finished answering."""


def get_mooncake_side_channel_port(vllm_config: VllmConfig) -> int:
    return (
        envs.VLLM_MOONCAKE_BOOTSTRAP_PORT
        + vllm_config.parallel_config.data_parallel_index
        * vllm_config.parallel_config.tensor_parallel_size
    )


def _make_async_zmq_ctx() -> zmq.asyncio.Context:
    """Make a ZMQ context that fits one socket set per in-flight pull.

    A pull holds a DEALER socket and a lost-peer monitor pair (three ZMQ
    sockets) until P has prefilled the request and sent its KV, so a busy D
    worker has many pulls in flight. libzmq's default of 1023 sockets per
    context caps that at 341 pulls; past it, opening a socket fails with
    EMFILE and the request fails. Raise the cap to what the process's file
    descriptor limit can back: a pull uses one descriptor per socket plus its
    TCP connection.
    """
    ctx = zmq.asyncio.Context()
    soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    max_sockets = ctx.get(zmq.SOCKET_LIMIT)
    if soft_limit != resource.RLIM_INFINITY:
        max_sockets = min(max_sockets, soft_limit // 2)
    if max_sockets > ctx.get(zmq.MAX_SOCKETS):
        ctx.set(zmq.MAX_SOCKETS, max_sockets)
    return ctx


@contextlib.contextmanager
def _lost_peer_monitor(sock: zmq.asyncio.Socket):
    monitor = sock.get_monitor_socket(_PULL_LOST_EVENTS)
    try:
        yield monitor
    finally:
        sock.disable_monitor()
        monitor.close(linger=0)


async def _recv_unless_lost(
    sock: zmq.asyncio.Socket, monitor: zmq.asyncio.Socket
) -> bytes | None:
    """Return the peer's next reply, or None once its connection is lost."""
    recv = asyncio.ensure_future(sock.recv())
    lost = asyncio.ensure_future(monitor.recv_multipart())
    try:
        await asyncio.wait((recv, lost), return_when=asyncio.FIRST_COMPLETED)
    finally:
        recv.cancel()
        lost.cancel()
    return recv.result() if recv.done() and not recv.cancelled() else None


def _async_loop(loop: asyncio.AbstractEventLoop):
    asyncio.set_event_loop(loop)
    loop.run_forever()


async def _cancel_loop_tasks() -> None:
    """Cancel every task of a background loop, then let it stop."""
    current = asyncio.current_task()
    tasks = [task for task in asyncio.all_tasks() if task is not current]
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


def _stop_loop(loop: asyncio.AbstractEventLoop, thread: threading.Thread) -> bool:
    """Cancel a background loop's tasks before stopping its thread."""
    if loop.is_closed():
        return not thread.is_alive()
    if loop.is_running():
        try:
            asyncio.run_coroutine_threadsafe(_cancel_loop_tasks(), loop).result(
                timeout=5.0
            )
        except (TimeoutError, asyncio.CancelledError) as e:
            logger.warning(
                "Waiting for the tasks of a Mooncake loop to cancel stopped "
                "early (%s); stopping it.",
                type(e).__name__,
            )
        except RuntimeError:
            pass
    # The loop may still be starting, so stopping it must not depend on
    # `is_running()`.
    with contextlib.suppress(RuntimeError):
        loop.call_soon_threadsafe(loop.stop)
    if thread.is_alive():
        thread.join(timeout=5.0)
        if thread.is_alive():
            logger.warning(
                "A Mooncake loop thread did not stop within 5 seconds; "
                "leaving its loop open."
            )
            return False
    if not loop.is_closed():
        loop.close()
    return True


def should_launch_bootstrap_server(
    parallel_config: ParallelConfig, *, external_address: str | None
) -> bool:
    if external_address is not None:
        return False
    # Only the TP=0, PP=0, PCP=0 worker of the designated engine should launch it.
    if get_tensor_model_parallel_rank() != 0:
        return False
    if get_pp_group().rank_in_group != 0:
        return False
    if (
        parallel_config.prefill_context_parallel_size > 1
        and get_pcp_group().rank_in_group != 0
    ):
        return False

    # In hybrid or external LB mode,
    # each instance should have its own bootstrap server.
    if parallel_config.local_engines_only:
        return parallel_config.data_parallel_rank_local == 0

    # In internal LB mode,
    # only the first data-parallel engine should launch the bootstrap server.
    return parallel_config.data_parallel_index == 0


def get_mooncake_bootstrap_addr(
    parallel_config: ParallelConfig,
    *,
    external_address: str | None,
    embedded_port: int | None,
) -> tuple[str, int]:
    """Resolve the registration endpoint. Decoders get it from each request."""
    if external_address is not None:
        host, port = split_host_port(external_address)
        if not host or not 1 <= port <= 65535:
            raise ValueError("bootstrap_server_address must specify a host and port")
        return host, port
    assert embedded_port is not None
    if parallel_config.local_engines_only:
        # In hybrid or external LB mode, connect to local server.
        host = "127.0.0.1"
    elif parallel_config.nnodes_within_dp > 1:
        # Internal LB multi-node TP/PP uses the model-parallel master as the
        # single bootstrap endpoint for all ranks in the engine.
        host = parallel_config.master_addr
    else:
        host = parallel_config.data_parallel_master_ip
    return host, embedded_port


async def register_worker_with_bootstrap(
    *,
    parallel_config: ParallelConfig,
    external_address: str | None,
    embedded_port: int | None,
    payload: RegisterWorkerPayload,
    timeout: float,
) -> None:
    """Register one producer worker with the bootstrap server with retry."""
    host, port = get_mooncake_bootstrap_addr(
        parallel_config,
        external_address=external_address,
        embedded_port=embedded_port,
    )
    url = make_zmq_path("http", host, port) + "/register"
    max_attempts = _BOOTSTRAP_MAX_ATTEMPTS
    backoff = 1.0
    for attempt in range(1, max_attempts + 1):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, json=payload.model_dump())
                response.raise_for_status()
            logger.debug("Successfully registered with bootstrap server at %s", url)
            return
        except (httpx.ConnectError, httpx.TimeoutException) as e:
            # Rank 0 may be busy registering a large memory segment.
            if attempt == max_attempts:
                break
            logger.warning(
                "Bootstrap registration attempt %d/%d for %s failed with %s: %s. "
                "Retrying in %.1fs.",
                attempt,
                max_attempts,
                payload,
                type(e).__name__,
                e,
                backoff,
            )
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 10.0)
        except Exception as e:
            err_msg = (
                e.response.text if isinstance(e, httpx.HTTPStatusError) else str(e)
            )
            logger.exception(
                "Error registering %s with bootstrap server: %s", payload, err_msg
            )
            raise
    raise RuntimeError(
        f"Failed to register {payload} with the Mooncake bootstrap server at "
        f"{url} after {max_attempts} attempts."
    )


async def query_bootstrap_workers(
    remote_bootstrap_addr: str, *, timeout: float
) -> dict[str, Any]:
    """Query a prefiller bootstrap server for its registered workers."""
    url = remote_bootstrap_addr + "/query"
    max_attempts = _BOOTSTRAP_MAX_ATTEMPTS
    async with httpx.AsyncClient(timeout=timeout) as client:
        retry_delay = 0.1
        for attempt in range(1, max_attempts + 1):
            try:
                response = await client.get(url)
                break
            except httpx.RequestError as e:
                if attempt == max_attempts:
                    raise
                logger.warning(
                    "Bootstrap query to %s failed on attempt %d/%d "
                    "(%s: %s); retrying in %.1f seconds",
                    remote_bootstrap_addr,
                    attempt,
                    max_attempts,
                    type(e).__name__,
                    e,
                    retry_delay,
                )
                await asyncio.sleep(retry_delay)
        response.raise_for_status()
        return response.json()


def wait_listener_ready(
    loop: asyncio.AbstractEventLoop,
    listener_coro: Coroutine[Any, Any, None],
    ready_event: threading.Event,
    *,
    connector_timeout: float,
) -> None:
    """Launch the sender listener on `loop` and wait until it registers."""
    # httpx applies the timeout to each phase (connect, read, write, pool)
    # rather than to the whole request, so budget for all four.
    max_attempts = _BOOTSTRAP_MAX_ATTEMPTS
    backoff_total = sum(min(2.0**i, 10.0) for i in range(max_attempts - 1))
    ready_timeout = max_attempts * 4 * connector_timeout + backoff_total + 30.0
    fut = asyncio.run_coroutine_threadsafe(listener_coro, loop)
    deadline = time.monotonic() + ready_timeout
    while not ready_event.wait(timeout=1.0):
        if fut.done():
            fut.result()
            raise RuntimeError("Mooncake sender listener exited before becoming ready.")
        if time.monotonic() > deadline:
            fut.cancel()
            raise RuntimeError(
                "Mooncake sender listener did not become ready within "
                f"{ready_timeout:.0f}s."
            )


async def run_sender_listener(
    ctx: zmq.asyncio.Context,
    hostname: str,
    ready_event: threading.Event,
    *,
    on_port_bound: Callable[[int], None],
    register: Callable[[], Awaitable[None]],
    handle_control: Callable[[bytes, bytes, zmq.asyncio.Socket], Awaitable[bool]],
    handle_request: Callable[
        [zmq.asyncio.Socket, bytes, bytes], Coroutine[Any, Any, None]
    ],
    expire_loop: Callable[[], Coroutine[Any, Any, None]] | None,
    layerwise: bool,
) -> None:
    """Bind the ROUTER side channel, register with bootstrap, and dispatch."""
    sock = ctx.socket(zmq.ROUTER)
    if layerwise:
        sock.setsockopt(zmq.LINGER, 0)
    # Per-request tasks avoid readiness HoL; transfer concurrency stays bounded.
    sender_tasks: set[asyncio.Task[None]] = set()
    try:
        port = sock.bind_to_random_port(f"tcp://{hostname}")
        on_port_bound(port)
        logger.debug(
            "Mooncake sender starting listening on path: tcp://%s:%d",
            hostname,
            port,
        )
        await register()
        if expire_loop is not None:
            sender_tasks.add(asyncio.create_task(expire_loop()))
        ready_event.set()
        while True:
            identity, metadata_bytes = await sock.recv_multipart()
            # Handle lease control inline so it never queues behind transfers.
            if await handle_control(identity, metadata_bytes, sock):
                continue
            task = asyncio.create_task(handle_request(sock, identity, metadata_bytes))
            sender_tasks.add(task)
            task.add_done_callback(sender_tasks.discard)
    except zmq.ContextTerminated:
        logger.debug("ZMQ context terminated, exiting Mooncake sender thread.")
    except Exception as e:
        logger.error("Error in Mooncake sender thread: %s. Exiting thread.", str(e))
        if layerwise:
            raise
    finally:
        if layerwise:
            sock.close(linger=0)
        pending_tasks = list(sender_tasks)
        for task in pending_tasks:
            task.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        if not layerwise:
            sock.close(linger=0)


__all__ = [
    "_BOOTSTRAP_MAX_ATTEMPTS",
    "_PULL_HEARTBEAT_IVL_MS",
    "_PULL_HEARTBEAT_TIMEOUT_MS",
    "_PULL_LOST_EVENTS",
    "_PeerLostError",
    "_async_loop",
    "_cancel_loop_tasks",
    "_lost_peer_monitor",
    "_make_async_zmq_ctx",
    "_recv_unless_lost",
    "_stop_loop",
    "get_mooncake_bootstrap_addr",
    "get_mooncake_side_channel_port",
    "make_zmq_socket",
    "query_bootstrap_workers",
    "register_worker_with_bootstrap",
    "run_sender_listener",
    "should_launch_bootstrap_server",
    "wait_listener_ready",
]
