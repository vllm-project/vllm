# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import os
import signal
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import cast

import pytest

from vllm.benchmarks.sweep.server import ServerProcess

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(not hasattr(os, "fork"), reason="Requires POSIX process groups"),
]


@pytest.mark.parametrize("stop_kwargs", [{}, {"grace_period": 1.0}])
@pytest.mark.parametrize("parent_exits", [False, True])
def test_stop_cleans_up_server_process_group(
    parent_exits: bool, stop_kwargs, reserve_ports
):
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
                "--host",
                "127.0.0.1",
                "--port",
                str(reserve_ports(1)[0]),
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
            process = getattr(server, "_server_process", None)
            if process is not None and process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)


class _HealthServer(HTTPServer):
    status = 200


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(cast(_HealthServer, self.server).status)
        self.end_headers()


@contextlib.contextmanager
def _health_server(status: int):
    with _HealthServer(("127.0.0.1", 0), _HealthHandler) as server:
        server.status = status
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield server
        finally:
            server.shutdown()


def _exiting_server(port: int) -> ServerProcess:
    cmd = [sys.executable, "-c", "", "--host", "127.0.0.1", "--port", str(port)]
    return ServerProcess(cmd, [], show_stdout=True)


def test_start_rejects_address_that_already_answers():
    """A stale listener must not be mistaken for the newly launched server."""
    with _health_server(200) as existing:
        server = _exiting_server(existing.server_port)
        with pytest.raises(RuntimeError, match="already answers"):
            server.start()
        assert not hasattr(server, "_server_process")


def test_wait_until_ready_rejects_answer_after_process_exits():
    """An address that starts answering after launch must not hide a dead server."""
    with _health_server(503) as other:
        server = _exiting_server(other.server_port)
        server.start()
        server._server_process.wait(timeout=10)
        other.status = 200
        with pytest.raises(RuntimeError, match="crashed with return code 0"):
            server.wait_until_ready(timeout=10)
