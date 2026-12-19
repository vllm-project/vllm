# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import os
import signal
import socket
import sys
from pathlib import Path

import pytest

from vllm.benchmarks.sweep.server import ServerProcess

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(not hasattr(os, "fork"), reason="Requires POSIX process groups"),
]


@pytest.mark.parametrize(
    ("overrides", "expected_address"),
    [
        ([], "http://[::1]:8123"),
        (["--port=8124"], "http://[::1]:8124"),
        (["--host", "127.0.0.1"], "http://127.0.0.1:8123"),
    ],
)
def test_server_address_uses_serve_config(
    tmp_path: Path, overrides: list[str], expected_address: str
) -> None:
    config = tmp_path / "serve.yaml"
    config.write_text("model: test-model\nhost: '::1'\nport: 8123\n", encoding="utf-8")
    server = ServerProcess(
        ["vllm", "serve", *overrides, "--config", str(config)],
        [],
        show_stdout=False,
    )

    assert server.server_address == expected_address


def test_custom_server_config_does_not_set_sweep_address() -> None:
    server = ServerProcess(
        ["custom-server", "--config", "server.toml", "--port", "8123"],
        [],
        show_stdout=False,
    )

    assert server.server_address == "http://localhost:8123"


@pytest.mark.parametrize("stop_kwargs", [{}, {"grace_period": 1.0}])
@pytest.mark.parametrize("parent_exits", [False, True])
def test_stop_cleans_up_server_process_group(parent_exits: bool, stop_kwargs):
    """Sweep cleanup must terminate workers even if the server already exited."""
    script = """
import os
import signal
import socket
import sys

with socket.create_connection(("127.0.0.1", int(sys.argv[1]))) as connection:
    if os.fork() == 0:
        # A graceful stop should signal the parent and allow it to drain workers.
        signal.signal(signal.SIGTERM, lambda *_: connection.sendall(b"T"))
        connection.sendall(b"R")
        connection.recv(1)
    elif sys.argv[2] == "True":
        os._exit(1)
    else:
        signal.pause()
"""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(10)
        server = ServerProcess(
            [
                sys.executable,
                "-c",
                script,
                str(listener.getsockname()[1]),
                str(parent_exits),
            ],
            [],
            show_stdout=True,
        )
        assert server.stop() is False
        try:
            with server:
                process = server._server_process
                connection, _ = listener.accept()
                with contextlib.closing(connection):
                    connection.settimeout(10)
                    assert connection.recv(1) == b"R"
                    if parent_exits:
                        assert process.wait(timeout=10) == 1
                    forced = server.stop(**stop_kwargs)
                    assert forced is ("grace_period" not in stop_kwargs)
                    assert server.stop() is False
                    assert connection.recv(1) == b"", "Server worker is still alive"
                    assert process.returncode is not None, "Server was not reaped"
        finally:
            # Keep failing regressions from leaking the deliberately orphaned worker.
            if server._server_process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(server._server_process.pid, signal.SIGKILL)
                server._server_process.wait(timeout=10)
