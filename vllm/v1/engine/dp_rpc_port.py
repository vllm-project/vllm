# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Report the process that holds the data parallel RPC port.

The rank 0 frontend binds `tcp://<master ip>:<rpc port>` for the data parallel
startup handshake. When a previous engine did not exit cleanly, that stale
process keeps the port (and the accelerator devices) alive, so the next engine
started in the same container fails to bind with a bare:

    zmq.error.ZMQError: Address already in use (addr='tcp://<node-ip>:29550')

The bind happens in the frontend process, so the error carries no hint about
the stale process that has to be stopped. This module turns that error into
one that names the holder and the way out.
"""

import contextlib
from collections.abc import Generator

import zmq

from vllm.utils.network_utils import find_listener_using_port, split_zmq_path


def _port_in_use_error(host: str, port: int) -> RuntimeError:
    """Return the error to report when the handshake port is taken."""
    holder = find_listener_using_port(port, host)
    if holder is None:
        return RuntimeError(
            f"The data parallel RPC port {host}:{port} is already in use, but "
            "the process holding it could not be identified. Stop the stale "
            "engine process that holds the port, or restart the container on "
            "that node, and try again."
        )
    return RuntimeError(
        f"The data parallel RPC port {host}:{port} is already in use by PID "
        f"{holder.pid} ({holder.name()}). This is usually a stale engine "
        "process that did not exit cleanly. Stop it (for example with "
        f"`kill -9 {holder.pid}`), or restart the container on that node, and "
        "try again."
    )


def _is_address_in_use(exc: zmq.ZMQError, port: int) -> bool:
    """Whether the error is a failed bind on an address that is taken."""
    message = str(exc)
    if getattr(exc, "errno", None) != zmq.EADDRINUSE and "in use" not in message:
        return False
    # The error names the address that could not be bound. It has to be the
    # handshake address, otherwise a different bind failed.
    return "addr=" not in message or f":{port}" in message


@contextlib.contextmanager
def dp_rpc_port_guard(address: str) -> Generator[None]:
    """Report the holder when the data parallel handshake port is taken.

    `address` is the handshake address that is bound. Only a TCP address is
    guarded: the local IPC transport is not held by another process.
    """
    try:
        yield
    except zmq.ZMQError as exc:
        scheme, host, port = split_zmq_path(address)
        if scheme != "tcp" or not port or not _is_address_in_use(exc, int(port)):
            raise
        raise _port_in_use_error(host, int(port)) from exc
