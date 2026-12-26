# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import errno
import os
import socket
import threading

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


def test_get_open_port(monkeypatch: pytest.MonkeyPatch):
    with monkeypatch.context() as m:
        m.setenv("VLLM_PORT", "5678")
        # make sure we can get multiple ports, even if the env var is set
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s1:
            s1.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s1.bind(("localhost", get_open_port()))
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2:
                s2.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s2.bind(("localhost", get_open_port()))
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s3:
                    s3.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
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
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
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
    released: list[int] = []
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
        m.setattr(network_utils, "_release_held_port", released.append)
        assert _call_with_timeout(get_open_port) == base + 10
    assert released == [base]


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
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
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


def test_consecutive_open_ports_stay_reserved(monkeypatch: pytest.MonkeyPatch):
    """Selecting a port reserves it, so the next call cannot return it.

    Callers do not bind between acquisitions. Issue #28498.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("", 0))
        start = probe.getsockname()[1]
    with monkeypatch.context() as m:
        m.setenv("VLLM_PORT", str(start))
        m.delenv("VLLM_DP_MASTER_PORT", raising=False)
        ports = [_call_with_timeout(get_open_port) for _ in range(3)]
    assert len(ports) == len(set(ports))
    for port in ports:
        with (
            socket.socket(socket.AF_INET, socket.SOCK_STREAM) as contender,
            pytest.raises(OSError) as exc_info,
        ):
            contender.bind(("127.0.0.1", port))
        assert exc_info.value.errno == errno.EADDRINUSE
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", port))
    for port in ports:
        network_utils.release_open_port(port)


def test_get_open_port_retries_address_in_use(monkeypatch: pytest.MonkeyPatch):
    """A bind conflict skips that port, and an exhausted scan raises."""
    binds: list[int] = []

    class FakeSocket:
        def __init__(self, *args, **kwargs):
            self._port = None

        def bind(self, address):
            port = address[1]
            binds.append(port)
            if port in (25000, 25001):
                raise OSError(errno.EADDRINUSE, "Address already in use")
            self._port = port

        def getsockname(self):
            return ("0.0.0.0", self._port)

        def setsockopt(self, *args, **kwargs):
            return None

        def close(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    monkeypatch.setattr(network_utils.socket, "socket", FakeSocket)
    assert network_utils._get_open_port(start_port=25000, max_attempts=5) == 25002
    assert binds == [25000, 25001, 25002]

    binds.clear()
    with pytest.raises(RuntimeError, match="Could not find open port"):
        network_utils._get_open_port(start_port=25000, max_attempts=2)
    assert binds == [25000, 25001]
    network_utils.release_open_port(25002)


def test_make_zmq_socket_retries_ephemeral_bind_conflict():
    """tcp://host:0 is retried when the kernel reports the port was taken."""
    binds: list[str] = []

    class FakeSocket:
        def setsockopt(self, *args, **kwargs):
            return None

        def bind(self, path: str):
            binds.append(path)
            if len(binds) == 1:
                raise zmq.ZMQError(errno.EADDRINUSE)

        def getsockopt(self, option):
            return b"tcp://127.0.0.1:0"

    class FakeCtx:
        def socket(self, socket_type):
            return FakeSocket()

    make_zmq_socket(FakeCtx(), "tcp://127.0.0.1:0", zmq.PULL)
    assert binds == ["tcp://127.0.0.1:0", "tcp://127.0.0.1:0"]


def test_make_zmq_socket_binds_held_open_port(monkeypatch: pytest.MonkeyPatch):
    """A port reserved by get_open_port is still bindable by libzmq."""
    with monkeypatch.context() as m:
        m.delenv("VLLM_PORT", raising=False)
        m.delenv("VLLM_DP_MASTER_PORT", raising=False)
        port = get_open_port()
    ctx = zmq.Context()
    zsock = None
    try:
        zsock = make_zmq_socket(ctx, f"tcp://127.0.0.1:{port}", zmq.PULL)
        endpoint = zsock.getsockopt(zmq.LAST_ENDPOINT).decode()
        assert endpoint.endswith(f":{port}")
    finally:
        if zsock is not None:
            zsock.close(linger=0)
        ctx.term()


def test_make_zmq_socket_keeps_explicit_port_on_conflict():
    """An explicit TCP port is not replaced; peers may already have it."""
    binds: list[str] = []

    class FakeSocket:
        def setsockopt(self, *args, **kwargs):
            return None

        def bind(self, path: str):
            binds.append(path)
            raise zmq.ZMQError(errno.EADDRINUSE)

    class FakeCtx:
        def socket(self, socket_type):
            return FakeSocket()

    with pytest.raises(zmq.ZMQError):
        make_zmq_socket(FakeCtx(), "tcp://127.0.0.1:29550", zmq.PULL)
    assert binds == ["tcp://127.0.0.1:29550"]


def _fd_count() -> int | None:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return None


def test_release_open_port_reuses_port_without_leaking_fds(
    monkeypatch: pytest.MonkeyPatch,
):
    """Releasing the reservation lets the same port be bound again."""
    with monkeypatch.context() as m:
        m.delenv("VLLM_PORT", raising=False)
        m.delenv("VLLM_DP_MASTER_PORT", raising=False)
        before = _fd_count()
        for _ in range(32):
            port = get_open_port()
            with (
                socket.socket(socket.AF_INET, socket.SOCK_STREAM) as contender,
                pytest.raises(OSError) as exc_info,
            ):
                contender.bind(("127.0.0.1", port))
            assert exc_info.value.errno == errno.EADDRINUSE
            network_utils.release_open_port(port)
            network_utils.release_open_port(port)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reused:
                reused.bind(("127.0.0.1", port))
        after = _fd_count()
    if before is not None and after is not None:
        assert after <= before + 4


def test_zmq_bind_releases_reservation_for_reuse(monkeypatch: pytest.MonkeyPatch):
    """After libzmq binds a reserved port, closing that socket frees it."""
    with monkeypatch.context() as m:
        m.delenv("VLLM_PORT", raising=False)
        m.delenv("VLLM_DP_MASTER_PORT", raising=False)
        before = _fd_count()
        for _ in range(8):
            port = get_open_port()
            ctx = zmq.Context()
            zsock = make_zmq_socket(ctx, f"tcp://127.0.0.1:{port}", zmq.PULL)
            assert port not in network_utils._held_ports
            with (
                socket.socket(socket.AF_INET, socket.SOCK_STREAM) as contender,
                pytest.raises(OSError) as exc_info,
            ):
                contender.bind(("127.0.0.1", port))
            assert exc_info.value.errno == errno.EADDRINUSE
            zsock.close(linger=0)
            ctx.term()
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reused:
                reused.bind(("127.0.0.1", port))
        after = _fd_count()
    if before is not None and after is not None:
        assert after <= before + 4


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
