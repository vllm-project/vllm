# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The data parallel handshake reports the process that holds the RPC port."""

import os
from types import SimpleNamespace

import pytest
import zmq

from vllm.utils.network_utils import find_listener_using_port
from vllm.v1.engine.dp_rpc_port import dp_rpc_port_guard


def _hold_port(address: str = "127.0.0.1") -> tuple[zmq.Socket, int]:
    """Hold a TCP port with a listening socket and return it with the port."""
    context = zmq.Context()
    socket = context.socket(zmq.ROUTER)
    socket.bind(f"tcp://{address}:0")
    endpoint = socket.getsockopt(zmq.LAST_ENDPOINT).decode()
    return socket, int(endpoint.rsplit(":", 1)[1])


def _bind(address: str) -> None:
    """Bind a ZMQ socket to `address`, which fails when it is taken."""
    context = zmq.Context()
    try:
        socket = context.socket(zmq.ROUTER)
        socket.bind(address)
    finally:
        context.destroy(linger=0)


def test_bind_failure_names_the_holder():
    """A failed bind reports the process that holds the port."""
    holder, port = _hold_port()
    try:
        with (
            pytest.raises(RuntimeError) as exc_info,
            dp_rpc_port_guard(f"tcp://127.0.0.1:{port}"),
        ):
            _bind(f"tcp://127.0.0.1:{port}")
    finally:
        holder.close()

    message = str(exc_info.value)
    assert f"127.0.0.1:{port}" in message
    assert f"PID {os.getpid()}" in message


def test_bind_failure_without_an_identifiable_holder(monkeypatch: pytest.MonkeyPatch):
    """The holder is reported as unknown when it cannot be identified."""
    monkeypatch.setattr(
        "vllm.v1.engine.dp_rpc_port.find_listener_using_port",
        lambda *args, **kwargs: None,
    )

    holder, port = _hold_port()
    try:
        with (
            pytest.raises(RuntimeError) as exc_info,
            dp_rpc_port_guard(f"tcp://127.0.0.1:{port}"),
        ):
            _bind(f"tcp://127.0.0.1:{port}")
    finally:
        holder.close()

    assert "could not be identified" in str(exc_info.value)


def test_other_bind_errors_are_not_rewritten():
    """An error that is not a taken address is passed through unchanged."""
    with (
        pytest.raises(zmq.ZMQError),
        dp_rpc_port_guard("tcp://127.0.0.1:29550"),
    ):
        raise zmq.ZMQError(zmq.EADDRNOTAVAIL, "Address not available")


def test_the_ipc_transport_is_not_guarded():
    """The local IPC transport is not held by another process."""
    with (
        pytest.raises(zmq.ZMQError),
        dp_rpc_port_guard("ipc:///tmp/vllm-dp-rpc-port-test"),
    ):
        raise zmq.ZMQError(
            zmq.EADDRINUSE, "Address already in use (addr='ipc:///tmp/x')"
        )


def test_listener_on_another_address_is_not_reported():
    """A listener on another address of the port does not hold the endpoint."""
    holder, port = _hold_port()
    try:
        assert find_listener_using_port(port, "192.0.2.1") is None
    finally:
        holder.close()


def test_wildcard_listener_holds_the_endpoint():
    """A wildcard listener owns every local address of the port."""
    holder, port = _hold_port("0.0.0.0")
    try:
        assert find_listener_using_port(port, "127.0.0.1") is not None
    finally:
        holder.close()


def test_the_bind_site_reports_the_holder(monkeypatch: pytest.MonkeyPatch):
    """The handshake bind reports the holder of the data parallel RPC port.

    This drives the real bind path with a real `ParallelConfig`, so the guard
    is exercised where the handshake address is bound rather than only through
    the helper.
    """
    from vllm.config.parallel import ParallelConfig
    from vllm.v1.engine.utils import launch_core_engines

    # The socket has to stay open: it holds the endpoint for the whole test.
    holder, port = _hold_port()
    try:
        parallel_config = ParallelConfig(
            data_parallel_size=2,
            data_parallel_size_local=1,
            data_parallel_rank=0,
        )
        parallel_config.data_parallel_master_ip = "127.0.0.1"
        parallel_config.data_parallel_rpc_port = port

        vllm_config = SimpleNamespace(
            parallel_config=parallel_config,
            model_config=SimpleNamespace(multimodal_config=None, is_moe=False),
            cache_config=SimpleNamespace(),
            needs_dp_coordinator=False,
            kv_transfer_config=None,
            shutdown_timeout=None,
            instance_id="vllm-dp-rpc-port-test",
        )

        with (
            pytest.raises(RuntimeError, match="already in use"),
            launch_core_engines(
                vllm_config,
                executor_class=object,  # type: ignore[arg-type]
                log_stats=False,
                addresses=SimpleNamespace(),
            ),
        ):
            pass
    finally:
        holder.close()
