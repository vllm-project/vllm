# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import errno
import ipaddress
import os
import socket
import sys
import tempfile
import threading
import warnings
from collections.abc import (
    Callable,
    Generator,
    Iterable,
    Sequence,
)
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import psutil
import zmq
import zmq.asyncio
from urllib3.util import parse_url

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_held_ports: dict[int, socket.socket] = {}
_held_ports_lock = threading.Lock()


@dataclass(slots=True)
class ZmqListener:
    """A supervisor-bound listener that a ZMQ socket can adopt."""

    address: str
    socket: socket.socket

    def close(self) -> None:
        self.socket.close()

    def cleanup(self) -> None:
        self.close()
        if self.address.startswith("ipc://"):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self.address.removeprefix("ipc://"))


def close_sockets(sockets: Sequence[zmq.Socket | zmq.asyncio.Socket]):
    for sock in sockets:
        if sock is not None:
            sock.close(linger=0)


def get_ip() -> str:
    host_ip = envs.VLLM_HOST_IP
    if "HOST_IP" in os.environ and "VLLM_HOST_IP" not in os.environ:
        logger.warning(
            "The environment variable HOST_IP is deprecated and ignored, as"
            " it is often used by Docker and other software to"
            " interact with the container's network stack. Please "
            "use VLLM_HOST_IP instead to set the IP address for vLLM processes"
            " to communicate with each other."
        )
    if host_ip:
        return host_ip

    # IP is not set, try to get it from the network interface

    # try ipv4
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))  # Doesn't need to be reachable
            return s.getsockname()[0]
    except Exception:
        pass

    # try ipv6
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_DGRAM) as s:
            # Google's public DNS server, see
            # https://developers.google.com/speed/public-dns/docs/using#addresses
            s.connect(("2001:4860:4860::8888", 80))  # Doesn't need to be reachable
            return s.getsockname()[0]
    except Exception:
        pass

    warnings.warn(
        "Failed to get the IP address, using 0.0.0.0 by default. "
        "The value can be set by the environment variable"
        " VLLM_HOST_IP or HOST_IP.",
        stacklevel=2,
    )
    return "0.0.0.0"


def is_valid_ipv6_address(address: str) -> bool:
    try:
        ipaddress.IPv6Address(address)
        return True
    except ValueError:
        return False


def split_host_port(host_port: str) -> tuple[str, int]:
    # ipv6
    if host_port.startswith("["):
        host, port = host_port.rsplit("]", 1)
        host = host[1:]
        port = port.split(":")[1]
        return host, int(port)
    else:
        host, port = host_port.split(":")
        return host, int(port)


def join_host_port(host: str, port: int) -> str:
    if is_valid_ipv6_address(host):
        return f"[{host}]:{port}"
    else:
        return f"{host}:{port}"


def get_distributed_init_method(ip: str, port: int) -> str:
    return get_tcp_uri(ip, port)


def get_file_store_init_method() -> str:
    return f"file://{tempfile.gettempdir()}/vllm_dist_{uuid4().hex}"


def get_tcp_uri(ip: str, port: int) -> str:
    if is_valid_ipv6_address(ip):
        return f"tcp://[{ip}]:{port}"
    else:
        return f"tcp://{ip}:{port}"


def get_open_zmq_ipc_path() -> str:
    base_rpc_path = envs.VLLM_RPC_BASE_PATH
    return f"ipc://{base_rpc_path}/{uuid4()}"


def get_open_zmq_inproc_path() -> str:
    return f"inproc://{uuid4()}"


def _get_reserved_port_range() -> range:
    """Ports reserved for the data parallel master process (empty if unset)."""
    if "VLLM_DP_MASTER_PORT" not in os.environ:
        return range(0)
    dp_master_port = envs.VLLM_DP_MASTER_PORT
    return range(dp_master_port, dp_master_port + 10)


def _bind_port(family: int, port: int) -> socket.socket:
    """Bind `port` (0 lets the kernel choose) and return the open socket.

    The bind is exclusive, so a concurrent probe fails with EADDRINUSE.
    SO_REUSEADDR is set afterwards: libzmq and TCPStore set it too and can
    still listen, while this socket keeps the port away from exclusive binds.
    """
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.bind(("", port))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return sock
    except BaseException:
        sock.close()
        raise


def _hold_socket(sock: socket.socket) -> int:
    port = sock.getsockname()[1]
    with _held_ports_lock:
        previous = _held_ports.pop(port, None)
        _held_ports[port] = sock
    if previous is not None:
        previous.close()
    return port


def _release_held_port(port: int) -> None:
    with _held_ports_lock:
        sock = _held_ports.pop(port, None)
    if sock is not None:
        sock.close()


def release_open_port(port: int) -> None:
    """Drop the reservation for `port`.

    The caller owns a reservation from `get_open_port` until the real
    listener has bound the port or that listener shuts down. Releasing
    while the listener is still open leaves the listener holding the port.
    Calling this for a port that is not reserved does nothing.
    """
    _release_held_port(port)


def release_open_ports(ports: Iterable[int | None]) -> None:
    """Drop reservations for each port in `ports`. Duplicate entries are ignored."""
    released: set[int] = set()
    for port in ports:
        if not port or port in released:
            continue
        released.add(port)
        release_open_port(port)


def release_all_open_ports() -> None:
    """Drop every port reservation held in this process.

    Engine and client shutdown use this. Ports handed to a listener earlier
    are already gone; this closes spares and anything still reserved.
    """
    with _held_ports_lock:
        ports = list(_held_ports)
    for port in ports:
        release_open_port(port)


def _release_bound_tcp_reservation(sock: Any) -> None:
    """Hand a reserved port to a ZMQ socket that has already bound it."""
    endpoint = sock.getsockopt(zmq.LAST_ENDPOINT)
    if isinstance(endpoint, bytes):
        endpoint = endpoint.decode()
    if not isinstance(endpoint, str) or not endpoint.startswith("tcp://"):
        return
    bound_port = split_zmq_path(endpoint)[2]
    if bound_port.isdigit() and bound_port != "0":
        release_open_port(int(bound_port))


def get_open_port() -> int:
    """Get an open port for the vLLM process to listen on.

    The returned port stays reserved until `release_open_port`, or until
    `make_zmq_socket` binds it. Bind a reserved port with SO_REUSEADDR, as
    libzmq and TCPStore do. An exclusive bind sees it as in use, including
    a later `get_open_port` call.

    An edge case to handle, is when we run data parallel,
    we need to avoid ports that are potentially used by
    the data parallel master process.
    Right now we reserve 10 ports for the data parallel master
    process. Currently it uses 2 ports.
    """
    reserved_port_range = _get_reserved_port_range()
    port = _get_open_port()
    if port in reserved_port_range:
        _release_held_port(port)
        port = _get_open_port(start_port=reserved_port_range.stop, max_attempts=1000)
    return port


def get_open_ports_list(count: int = 5) -> list[int]:
    """Get a list of unique open ports.

    When VLLM_PORT is set, scans upward from that port, advancing
    the start position after each find so every port is unique.
    """
    ports_set = set[int]()
    if envs.VLLM_PORT is not None:
        reserved_port_range = _get_reserved_port_range()
        next_port = envs.VLLM_PORT
        for _ in range(count):
            port = _get_open_port(start_port=next_port, max_attempts=1000)
            if port in reserved_port_range:
                _release_held_port(port)
                port = _get_open_port(
                    start_port=reserved_port_range.stop, max_attempts=1000
                )
            ports_set.add(port)
            next_port = port + 1
        return list(ports_set)
    else:
        while len(ports_set) < count:
            ports_set.add(get_open_port())

    return list(ports_set)


def _get_open_port(
    start_port: int | None = None,
    max_attempts: int | None = None,
) -> int:
    start_port = start_port if start_port is not None else envs.VLLM_PORT
    port = start_port
    if port is not None:
        attempts = 0
        while True:
            try:
                return _hold_socket(_bind_port(socket.AF_INET, port))
            except OSError:
                port += 1  # Increment port number if already in use
                logger.info("Port %d is already in use, trying port %d", port - 1, port)
            attempts += 1
            if max_attempts is not None and attempts >= max_attempts:
                raise RuntimeError(
                    f"Could not find open port after {max_attempts} "
                    f"attempts starting from port {start_port}"
                )
    # try ipv4
    try:
        return _hold_socket(_bind_port(socket.AF_INET, 0))
    except OSError:
        # try ipv6
        return _hold_socket(_bind_port(socket.AF_INET6, 0))


def find_process_using_port(port: int) -> psutil.Process | None:
    # TODO: We can not check for running processes with network
    # port on macOS. Therefore, we can not have a full graceful shutdown
    # of vLLM. For now, let's not look for processes in this case.
    # Ref: https://www.florianreinhard.de/accessdenied-in-psutil/
    if sys.platform.startswith("darwin"):
        return None

    our_pid = os.getpid()
    for conn in psutil.net_connections():
        if conn.laddr.port == port and (conn.pid is not None and conn.pid != our_pid):
            try:
                return psutil.Process(conn.pid)
            except psutil.NoSuchProcess:
                return None
    return None


def split_zmq_path(path: str) -> tuple[str, str, str]:
    """Split a zmq path into its parts."""
    parsed = parse_url(path)
    if not parsed.scheme:
        raise ValueError(f"Invalid zmq path: {path}")

    scheme = parsed.scheme
    host = parsed.hostname or ""
    port = "" if parsed.port is None else str(parsed.port)
    if scheme == "tcp" and not port and urlsplit(path).port == 0:
        # urllib3 < 2 parses port 0 (used by the tcp://host:0 placeholders)
        # as no port. urlsplit reads the port from the authority, so a ":0"
        # in the path stays part of the path.
        port = "0"
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]  # Remove brackets for IPv6 address

    if scheme == "tcp" and not all((host, port)):
        # The host and port fields are required for tcp
        raise ValueError(f"Invalid zmq path: {path}")

    if scheme != "tcp" and port:
        # port only makes sense with tcp
        raise ValueError(f"Invalid zmq path: {path}")

    return scheme, host, port


def make_zmq_path(scheme: str, host: str, port: int | None = None) -> str:
    """Make a ZMQ path from its parts.

    Args:
        scheme: The ZMQ transport scheme (e.g. tcp, ipc, inproc).
        host: The host - can be an IPv4 address, IPv6 address, or hostname.
        port: Optional port number, only used for TCP sockets.

    Returns:
        A properly formatted ZMQ path string.

    """
    if port is None:
        return f"{scheme}://{host}"
    if is_valid_ipv6_address(host):
        return f"{scheme}://[{host}]:{port}"
    return f"{scheme}://{host}:{port}"


# Adapted from: https://github.com/sgl-project/sglang/blob/v0.4.1/python/sglang/srt/utils.py#L783
# Apply the existing make_zmq_socket memory policy to every socket owner.
_ZMQ_LARGE_BUFFER_SIZE = 512 * 1024**2
_ZMQ_LARGE_BUFFER_MIN_TOTAL_MEMORY = 32 * 1024**3
_ZMQ_LARGE_BUFFER_MIN_AVAILABLE_MEMORY = 16 * 1024**3


def _get_zmq_socket_buffer_size() -> int:
    """Choose the shared libzmq and inherited-listener buffer policy."""
    mem = psutil.virtual_memory()
    # For systems with substantial memory (>32GB total, >16GB available):
    # - Set a large 0.5GB buffer to improve throughput
    # For systems with less memory:
    # - Use system default (-1) to avoid excessive memory consumption
    if (
        mem.total > _ZMQ_LARGE_BUFFER_MIN_TOTAL_MEMORY
        and mem.available > _ZMQ_LARGE_BUFFER_MIN_AVAILABLE_MEMORY
    ):
        return _ZMQ_LARGE_BUFFER_SIZE
    return -1


def make_zmq_socket(
    ctx: zmq.asyncio.Context | zmq.Context,  # type: ignore[name-defined]
    path: str,
    socket_type: Any,
    bind: bool | None = None,
    identity: bytes | None = None,
    linger: int | None = None,
    router_handover: bool = False,
    listener: socket.socket | None = None,
    heartbeat_ivl_ms: int | None = None,
    heartbeat_timeout_ms: int | None = None,
    before_connect: Callable[[zmq.Socket], None] | None = None,
) -> zmq.Socket | zmq.asyncio.Socket:  # type: ignore[name-defined]
    """Make a ZMQ socket with the proper bind/connect semantics.

    When supplied, `listener` is detached and its fd moves to libzmq.
    Heartbeat options are set here, before connecting: a connection keeps the
    options it started with.
    """
    socket = ctx.socket(socket_type)
    buf_size = _get_zmq_socket_buffer_size()

    if bind is None:
        bind = socket_type not in (zmq.PUSH, zmq.SUB, zmq.XSUB)
    if listener is not None and not bind:
        raise ValueError("An inherited ZMQ listener requires bind=True")

    if socket_type in (zmq.PULL, zmq.DEALER, zmq.ROUTER):
        socket.setsockopt(zmq.RCVHWM, 0)
        socket.setsockopt(zmq.RCVBUF, buf_size)

    if socket_type in (zmq.PUSH, zmq.DEALER, zmq.ROUTER):
        socket.setsockopt(zmq.SNDHWM, 0)
        socket.setsockopt(zmq.SNDBUF, buf_size)

    if socket_type == zmq.ROUTER and router_handover:
        # Let a new connection take over an identity left behind by a dead one.
        socket.setsockopt(zmq.ROUTER_HANDOVER, 1)

    if identity is not None:
        socket.setsockopt(zmq.IDENTITY, identity)

    if linger is not None:
        socket.setsockopt(zmq.LINGER, linger)

    if heartbeat_ivl_ms is not None:
        socket.setsockopt(zmq.HEARTBEAT_IVL, heartbeat_ivl_ms)

    if heartbeat_timeout_ms is not None:
        socket.setsockopt(zmq.HEARTBEAT_TIMEOUT, heartbeat_timeout_ms)

    if socket_type == zmq.XPUB:
        socket.setsockopt(zmq.XPUB_VERBOSE, True)

    if listener is not None:
        socket.setsockopt(zmq.USE_FD, listener.detach())

    # Determine if the path is a TCP socket with an IPv6 address.
    # Enable IPv6 on the zmq socket if so.
    scheme, host, port = split_zmq_path(path)
    if scheme == "tcp" and is_valid_ipv6_address(host):
        socket.setsockopt(zmq.IPV6, 1)

    if bind:
        # Port 0 is assigned inside bind. Retry that assignment on EADDRINUSE.
        # An explicit port is left unchanged: peers may already be using it.
        retriable = scheme == "tcp" and port in ("", "0")
        attempts = 3 if retriable else 1
        for attempt in range(attempts):
            try:
                socket.bind(path)
                break
            except zmq.ZMQError as exc:
                if (
                    not retriable
                    or exc.errno != errno.EADDRINUSE
                    or attempt + 1 == attempts
                ):
                    raise
                logger.info("ZMQ address %s is already in use, retrying bind", path)
        if scheme == "tcp":
            # libzmq is listening now, so the probe reservation can close.
            _release_bound_tcp_reservation(socket)
    else:
        if before_connect is not None:
            before_connect(socket)
        socket.connect(path)

    return socket


def make_zmq_listener(path: str, socket_type: Any) -> ZmqListener:
    """Bind and listen on a raw socket for later ZMQ adoption."""
    scheme, host, port = split_zmq_path(path)
    if scheme == "tcp":
        family = socket.AF_INET6 if is_valid_ipv6_address(host) else socket.AF_INET
        bind_address: str | tuple[str, int] = (host, int(port))
    elif scheme == "ipc":
        family = socket.AF_UNIX
        bind_address = path.removeprefix("ipc://")
        os.makedirs(os.path.dirname(bind_address), exist_ok=True)
    else:
        raise ValueError(f"Cannot inherit a {scheme} ZMQ listener")

    listener = socket.socket(family, socket.SOCK_STREAM)
    bound = False
    try:
        buf_size = _get_zmq_socket_buffer_size()
        if buf_size >= 0:
            # Accepted stream sockets inherit these settings from the listener.
            # ZMQ_USE_FD adopts this pre-created socket, so the policy belongs
            # here as well as on the eventual libzmq socket.
            if socket_type in (zmq.PULL, zmq.DEALER, zmq.ROUTER):
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, buf_size)
            if socket_type in (zmq.PUSH, zmq.DEALER, zmq.ROUTER):
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, buf_size)

        listener.bind(bind_address)
        bound = True
        listener.listen()
        if scheme == "tcp":
            path = get_tcp_uri(host, listener.getsockname()[1])
        return ZmqListener(address=path, socket=listener)
    except BaseException:
        listener.close()
        # A failed bind leaves any existing pathname owned by its listener.
        if scheme == "ipc" and bound:
            assert isinstance(bind_address, str)
            with contextlib.suppress(FileNotFoundError):
                os.unlink(bind_address)
        raise


@contextlib.contextmanager
def zmq_socket_ctx(
    path: str,
    socket_type: Any,
    bind: bool | None = None,
    linger: int = 0,
    identity: bytes | None = None,
    router_handover: bool = False,
) -> Generator[zmq.Socket]:
    """Context manager for a ZMQ socket."""
    ctx = zmq.Context()  # type: ignore[attr-defined]
    try:
        yield make_zmq_socket(
            ctx,
            path,
            socket_type,
            bind=bind,
            identity=identity,
            router_handover=router_handover,
        )
    except KeyboardInterrupt:
        logger.debug("Got Keyboard Interrupt.")
        raise
    finally:
        ctx.destroy(linger=linger)
