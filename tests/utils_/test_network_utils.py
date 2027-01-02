# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import socket
import threading
from unittest.mock import MagicMock

import psutil
import pytest
import zmq

from vllm.utils import network_utils
from vllm.utils.network_utils import (
    get_file_store_init_method,
    get_open_port,
    get_open_ports_list,
    get_tcp_uri,
    join_host_port,
    make_zmq_listener,
    make_zmq_path,
    make_zmq_socket,
    split_host_port,
    split_zmq_path,
)


def test_get_file_store_init_method_is_unique():
    init_methods = {get_file_store_init_method() for _ in range(2)}

    assert len(init_methods) == 2
    assert all(method.startswith("file://") for method in init_methods)


def _call_with_timeout(func, timeout: float = 10.0):
    """Run func in a daemon thread so a livelock regression fails the test
    quickly instead of hanging the suite."""
    result: dict = {}

    def target():
        try:
            result["value"] = func()
        except BaseException as e:
            result["error"] = e

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), f"call did not finish within {timeout}s"
    if "error" in result:
        raise result["error"]
    return result["value"]


@pytest.mark.parametrize(
    "family,source_ip,expected_ip",
    [
        (socket.AF_INET, "10.100.208.2", "10.100.208.2"),
        (socket.AF_INET6, "fd00::2", "fd00::2"),
        (socket.AF_INET, "127.0.0.1", "10.0.0.2"),
        (socket.AF_INET, "127.0.1.1", "10.0.0.2"),
        (socket.AF_INET6, "::1", "10.0.0.2"),
    ],
)
def test_get_ip_uses_non_loopback_route(
    monkeypatch: pytest.MonkeyPatch, family, source_ip, expected_ip
):
    monkeypatch.delenv("VLLM_HOST_IP", raising=False)
    sock = MagicMock()
    sock.__enter__.return_value = sock
    sock.getsockname.side_effect = [(source_ip, 0), ("10.0.0.2", 0)]
    monkeypatch.setattr(socket, "socket", lambda *args: sock)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(family, socket.SOCK_DGRAM, 0, "", (source_ip, 80))],
    )
    assert network_utils.get_ip("head-node") == expected_ip
    monkeypatch.setenv("VLLM_HOST_IP", "10.1.2.3")
    assert network_utils.get_ip("head-node") == "10.1.2.3"


@pytest.mark.parametrize("first_error", [None, OSError("no IPv6 route")])
def test_get_ip_tries_next_peer_before_default(monkeypatch, first_error):
    monkeypatch.delenv("VLLM_HOST_IP", raising=False)
    answers = [
        (socket.AF_INET6, socket.SOCK_DGRAM, 0, "", ("::1", 80, 0, 0)),
        (socket.AF_INET, socket.SOCK_DGRAM, 0, "", ("10.0.0.1", 80)),
    ]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: answers)
    sock = MagicMock()
    sock.__enter__.return_value = sock
    sources = {"::1": "::1", "10.0.0.1": "10.0.0.2", "8.8.8.8": "192.0.2.1"}

    def connect(addr):
        if addr[0] == "::1" and first_error is not None:
            raise first_error
        sock.getsockname.return_value = (sources[addr[0]], 0)

    sock.connect.side_effect = connect
    monkeypatch.setattr(socket, "socket", lambda *args: sock)

    assert network_utils.get_ip("head-node") == "10.0.0.2"


def test_get_ip_skips_scoped_ipv6_before_link_local_ipv4(monkeypatch):
    monkeypatch.delenv("VLLM_HOST_IP", raising=False)
    answers = [
        (socket.AF_INET6, socket.SOCK_DGRAM, 0, "", ("::1", 80, 0, 0)),
        (socket.AF_INET6, socket.SOCK_DGRAM, 0, "", ("fe80::1", 80, 0, 4)),
        (socket.AF_INET, socket.SOCK_DGRAM, 0, "", ("169.254.2.1", 80)),
    ]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: answers)
    sources = [("::1", 0, 0, 0), ("fe80::2", 0, 0, 4), ("169.254.2.2", 0)]
    sockets = []

    def make_socket(family, kind):
        index = len(sockets)
        assert (family, kind) == answers[index][:2]
        sock = MagicMock()
        sock.__enter__.return_value = sock
        sock.getsockname.return_value = sources[index]
        sockets.append(sock)
        return sock

    monkeypatch.setattr(socket, "socket", make_socket)
    assert network_utils.get_ip("head-node") == "169.254.2.2"
    assert len(sockets) == len(answers)
    for sock, answer in zip(sockets, answers):
        sock.connect.assert_called_once_with(answer[-1])


def test_set_gloo_interface_for_preserves_overrides(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "")
    loopback = next(
        name
        for name, addrs in psutil.net_if_addrs().items()
        if any(addr.address == "127.0.0.1" for addr in addrs)
    )
    network_utils.set_gloo_interface_for("127.0.0.1")
    assert os.environ["GLOO_SOCKET_IFNAME"] == loopback
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "eth9")
    network_utils.set_gloo_interface_for("127.0.0.1")
    assert os.environ["GLOO_SOCKET_IFNAME"] == "eth9"


def test_get_open_port(monkeypatch: pytest.MonkeyPatch):
    with monkeypatch.context() as m:
        m.setenv("VLLM_PORT", "5678")
        # make sure we can get multiple ports, even if the env var is set
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s1:
            s1.bind(("localhost", get_open_port()))
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2:
                s2.bind(("localhost", get_open_port()))
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s3:
                    s3.bind(("localhost", get_open_port()))


def test_get_open_port_vllm_port_in_dp_reserved_range(
    monkeypatch: pytest.MonkeyPatch,
):
    # VLLM_PORT falling inside the data-parallel reserved window used to make
    # get_open_port() loop forever (issue #50024). It must instead return a
    # port outside the reserved range.
    with monkeypatch.context() as m:
        m.setenv("VLLM_DP_MASTER_PORT", "5680")
        # 5682 is inside [5680, 5690).
        m.setenv("VLLM_PORT", "5682")
        port = _call_with_timeout(get_open_port)
        assert port not in range(5680, 5690)


def test_get_open_ports_list_with_vllm_port(monkeypatch: pytest.MonkeyPatch):
    with monkeypatch.context() as m:
        m.setenv("VLLM_PORT", "5678")
        ports = get_open_ports_list(5)
        assert len(ports) == 5
        assert len(set(ports)) == 5, "ports must be unique"

        # verify every port is actually bindable
        sockets = []
        try:
            for p in ports:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.bind(("localhost", p))
                sockets.append(s)
        finally:
            for s in sockets:
                s.close()


def test_get_open_port_skips_reserved_dp_master_ports(
    monkeypatch: pytest.MonkeyPatch,
):
    """VLLM_PORT == VLLM_DP_MASTER_PORT must not livelock by returning the
    same free-but-reserved port forever (upstream issue #50024)."""
    base = 42123
    with monkeypatch.context() as m:
        m.setenv("VLLM_PORT", str(base))
        m.setenv("VLLM_DP_MASTER_PORT", str(base))
        port = _call_with_timeout(get_open_port)
        assert port >= base + 10


def test_get_open_ports_list_skips_reserved_dp_master_ports(
    monkeypatch: pytest.MonkeyPatch,
):
    """The VLLM_PORT band scan must not hand out ports inside the window
    reserved for the data parallel master process."""
    base = 42223
    reserved = range(base, base + 10)
    with monkeypatch.context() as m:
        m.setenv("VLLM_PORT", str(base))
        m.setenv("VLLM_DP_MASTER_PORT", str(base))
        ports = _call_with_timeout(lambda: get_open_ports_list(5))
        assert len(ports) == 5
        assert len(set(ports)) == 5, "ports must be unique"
        assert all(p not in reserved for p in ports)


def test_get_open_port_ephemeral_skips_reserved_range(
    monkeypatch: pytest.MonkeyPatch,
):
    """An ephemeral port that happens to fall in the reserved range is
    replaced by a rescan starting past the range."""
    base = 42323
    with monkeypatch.context() as m:
        m.delenv("VLLM_PORT", raising=False)
        m.setenv("VLLM_DP_MASTER_PORT", str(base))
        m.setattr(
            network_utils,
            "_get_open_port",
            lambda start_port=None, max_attempts=None: (
                base if start_port is None else start_port
            ),
        )
        assert _call_with_timeout(get_open_port) == base + 10


def test_get_open_port_ephemeral_without_dp_master_port(
    monkeypatch: pytest.MonkeyPatch,
):
    """Without VLLM_PORT and VLLM_DP_MASTER_PORT, an ephemeral port is
    returned as before."""
    with monkeypatch.context() as m:
        m.delenv("VLLM_PORT", raising=False)
        m.delenv("VLLM_DP_MASTER_PORT", raising=False)
        port = _call_with_timeout(get_open_port)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("localhost", port))


@pytest.mark.parametrize(
    "path,expected",
    [
        ("ipc://some_path", ("ipc", "some_path", "")),
        ("tcp://127.0.0.1:5555", ("tcp", "127.0.0.1", "5555")),
        ("tcp://[::1]:5555", ("tcp", "::1", "5555")),  # IPv6 address
        # Port 0 = ephemeral port; urllib3 < 2 parses it as no port.
        ("tcp://10.0.0.1:0", ("tcp", "10.0.0.1", "0")),
        ("tcp://[::1]:0", ("tcp", "::1", "0")),
        ("inproc://some_identifier", ("inproc", "some_identifier", "")),
    ],
)
def test_split_zmq_path(path, expected):
    assert split_zmq_path(path) == expected


@pytest.mark.parametrize(
    "invalid_path",
    [
        "invalid_path",  # Missing scheme
        "tcp://127.0.0.1",  # Missing port
        "tcp://[::1]",  # Missing port for IPv6
        "tcp://:5555",  # Missing host
        "tcp://127.0.0.1/path:0",  # The ":0" is part of the path, not a port
    ],
)
def test_split_zmq_path_invalid(invalid_path):
    with pytest.raises(ValueError):
        split_zmq_path(invalid_path)


def test_make_zmq_socket_ipv6():
    # Check if IPv6 is supported by trying to create an IPv6 socket
    try:
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        sock.close()
    except OSError:
        pytest.skip("IPv6 is not supported on this system")

    ctx = zmq.Context()
    ipv6_path = "tcp://[::]:5555"  # IPv6 loopback address
    socket_type = zmq.REP  # Example socket type

    # Create the socket
    zsock: zmq.Socket = make_zmq_socket(ctx, ipv6_path, socket_type)

    # Verify that the IPV6 option is set
    assert zsock.getsockopt(zmq.IPV6) == 1, (
        "IPV6 option should be enabled for IPv6 addresses"
    )

    # Clean up
    zsock.close()
    ctx.term()


@pytest.mark.parametrize("scheme", ["tcp", "ipc"])
def test_make_zmq_socket_adopts_listener(tmp_path, scheme):
    path = (
        "tcp://127.0.0.1:0" if scheme == "tcp" else f"ipc://{tmp_path}/inherited.sock"
    )
    listener = make_zmq_listener(path, zmq.ROUTER)
    ctx = zmq.Context()
    router = dealer = None
    try:
        router = make_zmq_socket(
            ctx,
            listener.address,
            zmq.ROUTER,
            bind=True,
            listener=listener.socket,
        )
        assert listener.socket.fileno() == -1
        dealer = make_zmq_socket(
            ctx, listener.address, zmq.DEALER, bind=False, identity=b"client"
        )
        dealer.send(b"ping")
        assert router.recv_multipart() == [b"client", b"ping"]
    finally:
        if router is not None:
            router.close(linger=0)
        if dealer is not None:
            dealer.close(linger=0)
        ctx.term()
        listener.cleanup()


def test_make_zmq_listener_failed_ipc_bind_keeps_existing_path(tmp_path):
    path = tmp_path / "taken.sock"
    owner = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    owner.bind(str(path))
    owner.listen()
    try:
        with pytest.raises(OSError, match="Address already in use"):
            make_zmq_listener(f"ipc://{path}", zmq.ROUTER)

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(str(path))
    finally:
        owner.close()


def test_make_zmq_path():
    assert make_zmq_path("tcp", "127.0.0.1", 5555) == "tcp://127.0.0.1:5555"
    assert make_zmq_path("tcp", "::1", 5555) == "tcp://[::1]:5555"


def test_get_tcp_uri():
    assert get_tcp_uri("127.0.0.1", 5555) == "tcp://127.0.0.1:5555"
    assert get_tcp_uri("::1", 5555) == "tcp://[::1]:5555"


def test_split_host_port():
    # valid ipv4
    assert split_host_port("127.0.0.1:5555") == ("127.0.0.1", 5555)
    # invalid ipv4
    with pytest.raises(ValueError):
        # multi colon
        split_host_port("127.0.0.1::5555")
    with pytest.raises(ValueError):
        # tailing colon
        split_host_port("127.0.0.1:5555:")
    with pytest.raises(ValueError):
        # no colon
        split_host_port("127.0.0.15555")
    with pytest.raises(ValueError):
        # none int port
        split_host_port("127.0.0.1:5555a")

    # valid ipv6
    assert split_host_port("[::1]:5555") == ("::1", 5555)
    # invalid ipv6
    with pytest.raises(ValueError):
        # multi colon
        split_host_port("[::1]::5555")
    with pytest.raises(IndexError):
        # no colon
        split_host_port("[::1]5555")
    with pytest.raises(ValueError):
        # none int port
        split_host_port("[::1]:5555a")


def test_join_host_port():
    assert join_host_port("127.0.0.1", 5555) == "127.0.0.1:5555"
    assert join_host_port("::1", 5555) == "[::1]:5555"


def test_zmq_socket_ctx_propagates_keyboard_interrupt():
    # The API server turns SIGTERM during startup into KeyboardInterrupt while
    # launch_core_engines waits for the engines inside this context.
    with (
        pytest.raises(KeyboardInterrupt),
        network_utils.zmq_socket_ctx(
            network_utils.get_open_zmq_ipc_path(), zmq.ROUTER, bind=True
        ) as sock,
    ):
        raise KeyboardInterrupt("terminated")

    assert sock.closed
