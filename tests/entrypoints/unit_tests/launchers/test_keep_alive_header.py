# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Only HTTP/1.1 responses that keep the connection open announce the timeout.
In particular a WebSocket handshake must not: some clients then refuse it."""

import asyncio
import socket

import pytest
from fastapi import FastAPI, WebSocket

from vllm.entrypoints.launchers.launcher import serve_http

ANNOUNCED = ["connection: keep-alive", "keep-alive: timeout=7"]
UPGRADE = (
    "Connection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\n"
    "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
)


async def connection_headers(port: int, path: str, version: str, headers: str):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(f"GET {path} HTTP/{version}\r\nHost: a\r\n{headers}\r\n".encode())
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10)
    finally:
        writer.close()
    lines = head.decode().lower().splitlines()
    return sorted(x for x in lines if x.startswith(("connection:", "keep-alive:")))


@pytest.mark.asyncio
@pytest.mark.parametrize("http", ["h11", "httptools"])
@pytest.mark.parametrize("timeout", [7, 0])
async def test_only_persistent_responses_announce_the_timeout(http, timeout):
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()

    async def raw(scope, receive, send):
        start = {"type": "http.response.start", "status": 204}
        if scope["path"] == "/raw/closing":
            start["headers"] = [(b"connection", b"close")]
        await send(start)
        await send({"type": "http.response.body"})

    app.mount("/raw", raw)
    app.state.engine_client = None
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    task = asyncio.create_task(
        serve_http(
            app,
            sock,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            http=http,
            timeout_keep_alive=timeout,
        )
    )
    try:
        while not getattr(getattr(app.state, "server", None), "started", False):
            assert not task.done()
            await asyncio.sleep(0.01)

        announced = ANNOUNCED if timeout else []
        close = ["connection: close"]
        assert await connection_headers(port, "/health", "1.1", "") == announced
        assert await connection_headers(port, "/missing", "1.1", "") == announced
        assert (
            await connection_headers(port, "/health", "1.1", "Connection: close\r\n")
            == close
        )
        two_lines = "Connection: foo\r\nConnection: close\r\n"
        assert await connection_headers(port, "/health", "1.1", two_lines) == close
        assert await connection_headers(port, "/raw/bare", "1.1", "") == announced
        assert await connection_headers(port, "/raw/closing", "1.1", "") == close
        assert await connection_headers(port, "/health", "1.0", "") == close
        assert await connection_headers(port, "/ws", "1.1", UPGRADE) == [
            "connection: upgrade"
        ]
    finally:
        app.state.server.should_exit = True
        shutdown_coro = await asyncio.wait_for(task, timeout=10)
        shutdown_coro.close()
