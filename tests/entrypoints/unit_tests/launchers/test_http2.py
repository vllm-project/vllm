# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for HTTP/2 cleartext (h2c) and HTTP/1.1 sharing one port."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import ssl
from typing import Any

import h2.config
import h2.connection
import h2.events
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse

from vllm.entrypoints.launchers.http2 import install_http2_protocol
from vllm.entrypoints.launchers.launcher import NoSignalServer

TIMEOUT_S = 10

LARGE_PAYLOAD = bytes(range(256)) * 800


class _AsyncH2Client:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.reader = reader
        self.writer = writer
        self.conn = h2.connection.H2Connection(
            h2.config.H2Configuration(client_side=True)
        )
        self.statuses: dict[int, int] = {}
        self.headers: dict[int, list[tuple[bytes, bytes]]] = {}
        self.data: dict[int, bytearray] = {}
        self.ended: set[int] = set()
        self.goaway = False

    @classmethod
    async def connect(cls, port: int, *, fragmented_preface: bool = False):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        client = cls(reader, writer)
        client.conn.initiate_connection()
        outgoing = client.conn.data_to_send()
        if fragmented_preface:
            writer.write(outgoing[:4])
            await writer.drain()
            await asyncio.sleep(0.01)
            writer.write(outgoing[4:])
        else:
            writer.write(outgoing)
        await writer.drain()
        return client

    async def send_request(
        self,
        stream_id: int,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: list[tuple[bytes, bytes]] | None = None,
        body_chunks: list[bytes] | None = None,
    ) -> None:
        request_headers = [
            (b":method", method.encode("ascii")),
            (b":scheme", b"http"),
            (b":authority", b"127.0.0.1"),
            (b":path", path.encode("ascii")),
        ]
        if headers:
            request_headers.extend(headers)
        end_stream = body is None and body_chunks is None
        self.conn.send_headers(stream_id, request_headers, end_stream=end_stream)
        if body is not None:
            self.conn.send_data(stream_id, body, end_stream=True)
        if body_chunks is not None:
            for index, chunk in enumerate(body_chunks):
                self.conn.send_data(
                    stream_id, chunk, end_stream=index == len(body_chunks) - 1
                )
        self._flush()

    def _flush(self) -> None:
        outgoing = self.conn.data_to_send()
        if outgoing:
            self.writer.write(outgoing)

    def _record(
        self, events: list[Any], *, auto_ack: bool
    ) -> list[tuple[bytes, int, int]]:
        frames: list[tuple[bytes, int, int]] = []
        for event in events:
            if isinstance(event, h2.events.ResponseReceived):
                stream_id = event.stream_id
                self.headers[stream_id] = list(event.headers)
                for name, value in event.headers:
                    if name == b":status":
                        self.statuses[stream_id] = int(value)
            elif isinstance(event, h2.events.DataReceived):
                self.data.setdefault(event.stream_id, bytearray()).extend(event.data)
                frames.append(
                    (event.data, event.flow_controlled_length, event.stream_id)
                )
                if auto_ack:
                    self.conn.acknowledge_received_data(
                        event.flow_controlled_length, event.stream_id
                    )
            elif isinstance(event, (h2.events.StreamEnded, h2.events.StreamReset)):
                self.ended.add(event.stream_id)
            elif isinstance(event, h2.events.ConnectionTerminated):
                self.goaway = True
        return frames

    async def read_until(
        self,
        predicate: Any,
        *,
        timeout: float = TIMEOUT_S,
        auto_ack: bool = True,
    ) -> list[tuple[bytes, int, int]]:
        frames: list[tuple[bytes, int, int]] = []
        deadline = asyncio.get_running_loop().time() + timeout
        while not predicate():
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError("timed out waiting for HTTP/2 frames")
            raw = await asyncio.wait_for(self.reader.read(65536), remaining)
            if not raw:
                self.goaway = True
                break
            frames.extend(self._record(self.conn.receive_data(raw), auto_ack=auto_ack))
            self._flush()
            await self.writer.drain()
        return frames

    async def collect_available(self, timeout: float) -> list[tuple[bytes, int, int]]:
        frames: list[tuple[bytes, int, int]] = []
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            try:
                raw = await asyncio.wait_for(self.reader.read(65536), remaining)
            except TimeoutError:
                break
            if not raw:
                break
            frames.extend(self._record(self.conn.receive_data(raw), auto_ack=False))
            self._flush()
            await self.writer.drain()
        return frames

    async def acknowledge(self, frames: list[tuple[bytes, int, int]]) -> None:
        for _, flow_controlled_length, stream_id in frames:
            self.conn.acknowledge_received_data(flow_controlled_length, stream_id)
        self._flush()
        await self.writer.drain()

    async def close(self) -> None:
        self.writer.close()
        with contextlib.suppress(Exception):
            await self.writer.wait_closed()


async def _start_server(
    app: Any,
    *,
    http2: bool = True,
    peer_loads: tuple[list[int], int] | None = None,
) -> tuple[NoSignalServer, asyncio.Task, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    config = uvicorn.Config(
        app, lifespan="on", log_level="warning", timeout_keep_alive=5
    )
    config.load()
    if http2:
        assert install_http2_protocol(config)
    server = NoSignalServer(config, peer_loads=peer_loads)
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        assert not task.done(), task.result()
        await asyncio.sleep(0.01)
    return server, task, port


async def _stop_server(server: NoSignalServer, task: asyncio.Task) -> None:
    server.should_exit = True
    await asyncio.wait_for(task, TIMEOUT_S)


async def _http11_request(port: int, raw: bytes) -> bytes:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(raw)
        await writer.drain()
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), TIMEOUT_S)
        body = b""
        for line in head.split(b"\r\n"):
            if line.lower().startswith(b"content-length:"):
                length = int(line.split(b":", 1)[1])
                body = await asyncio.wait_for(reader.readexactly(length), TIMEOUT_S)
        return head + body
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


@pytest.mark.asyncio
async def test_http2_http11_share_port_and_upgrade_body_preserved():
    app = FastAPI()

    @app.get("/hello")
    async def hello():
        return {"ok": True}

    @app.post("/echo")
    async def echo(request: Request):
        return {"body": (await request.body()).decode()}

    loads = [0]
    server, task, port = await _start_server(app, peer_loads=(loads, 0))
    client = await _AsyncH2Client.connect(port, fragmented_preface=True)
    try:
        await client.send_request(1, "GET", "/hello")
        await client.read_until(lambda: 1 in client.ended)
        assert client.statuses[1] == 200
        assert bytes(client.data[1]) == b'{"ok":true}'

        await client.send_request(
            3,
            "POST",
            "/echo",
            headers=[(b"content-type", b"application/octet-stream")],
            body_chunks=[b"hello", b" ", b"world"],
        )
        await client.read_until(lambda: 3 in client.ended)
        assert client.statuses[3] == 200
        assert bytes(client.data[3]) == b'{"body":"hello world"}'
        assert loads[0] >= 1

        plain = await _http11_request(
            port, b"GET /hello HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n"
        )
        assert plain.startswith(b"HTTP/1.1 200 OK")
        assert plain.endswith(b'{"ok":true}')

        upgrade = await _http11_request(
            port,
            b"POST /echo HTTP/1.1\r\n"
            b"Host: t\r\n"
            b"Connection: Upgrade, HTTP2-Settings\r\n"
            b"Upgrade: h2c\r\n"
            b"HTTP2-Settings: AAMAAABkAAQAAP__\r\n"
            b"Content-Length: 5\r\n\r\n"
            b"hello",
        )
        assert upgrade.startswith(b"HTTP/1.1 200 OK")
        assert upgrade.endswith(b'{"body":"hello"}')
    finally:
        await client.close()
        await _stop_server(server, task)
    assert loads[0] == 2**31 - 1


@pytest.mark.asyncio
async def test_h2c_multiplexing_streaming_and_flow_control():
    gate = asyncio.Event()
    app = FastAPI()

    @app.get("/gate")
    async def gate_route():
        async def stream():
            yield "first"
            await gate.wait()
            yield "second"

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/large")
    async def large():
        return Response(content=LARGE_PAYLOAD)

    server, task, port = await _start_server(app)
    client = await _AsyncH2Client.connect(port)
    try:
        await client.send_request(1, "GET", "/gate")
        await client.send_request(3, "GET", "/gate")
        await client.read_until(lambda: bytes(client.data.get(1, b"")) == b"first")
        assert 1 not in client.ended
        assert 3 not in client.ended
        gate.set()
        await client.read_until(lambda: client.ended >= {1, 3})
        assert bytes(client.data[1]) == b"firstsecond"
        assert bytes(client.data[3]) == b"firstsecond"

        await client.send_request(5, "GET", "/large")
        unacked = await client.collect_available(0.2)
        assert unacked
        assert 5 not in client.ended
        assert len(client.data[5]) <= 65535
        await client.acknowledge(unacked)
        while 5 not in client.ended:
            before = len(client.data.get(5, b""))
            frames = await client.read_until(
                lambda before=before: (
                    len(client.data.get(5, b"")) > before or 5 in client.ended
                ),
                auto_ack=False,
            )
            await client.acknowledge(frames)
        assert bytes(client.data[5]) == LARGE_PAYLOAD
    finally:
        await client.close()
        await _stop_server(server, task)


@pytest.mark.asyncio
async def test_h2c_stream_reset_delivers_disconnect_and_cleans_up():
    started = asyncio.Event()
    disconnected = asyncio.Event()
    app = FastAPI()

    @app.post("/wait")
    async def wait(request: Request):
        started.set()
        while not await request.is_disconnected():
            await asyncio.sleep(0.01)
        disconnected.set()
        return {"done": True}

    server, task, port = await _start_server(app)
    client = await _AsyncH2Client.connect(port)
    try:
        client.conn.send_headers(
            1,
            [
                (b":method", b"POST"),
                (b":scheme", b"http"),
                (b":authority", b"127.0.0.1"),
                (b":path", b"/wait"),
            ],
            end_stream=False,
        )
        client._flush()
        await client.writer.drain()
        await asyncio.wait_for(started.wait(), TIMEOUT_S)
        client.conn.reset_stream(1, error_code=8)
        client._flush()
        await client.writer.drain()
        await asyncio.wait_for(disconnected.wait(), TIMEOUT_S)
        deadline = asyncio.get_running_loop().time() + TIMEOUT_S
        while (
            server.server_state.tasks and asyncio.get_running_loop().time() < deadline
        ):
            await asyncio.sleep(0.01)
        assert not server.server_state.tasks
    finally:
        await client.close()
        await _stop_server(server, task)
    assert not server.server_state.connections
    assert not server.server_state.tasks


@pytest.mark.asyncio
async def test_h2c_shutdown_sends_goaway_and_closes_connection():
    app = FastAPI()

    @app.get("/hello")
    async def hello():
        return {"ok": True}

    server, task, port = await _start_server(app)
    client = await _AsyncH2Client.connect(port)
    try:
        deadline = asyncio.get_running_loop().time() + TIMEOUT_S
        while not server.server_state.connections and (
            asyncio.get_running_loop().time() < deadline
        ):
            await asyncio.sleep(0.01)
        server.should_exit = True
        await client.read_until(lambda: client.goaway, timeout=TIMEOUT_S)
        assert client.goaway
    finally:
        await client.close()
        await _stop_server(server, task)
    assert not server.server_state.connections


def test_install_http2_protocol_swaps_protocol_and_rejects_tls():
    app = FastAPI()
    config = uvicorn.Config(app, lifespan="on", log_level="warning")
    config.load()
    original = config.http_protocol_class
    assert install_http2_protocol(config)
    assert config.http_protocol_class is not original
    assert config.http_protocol_class._vllm_original_protocol_class is original
    assert not install_http2_protocol(config)

    tls_config = uvicorn.Config(app, lifespan="on", log_level="warning")
    tls_config.load()
    tls_config.ssl = ssl.create_default_context()
    with pytest.raises(ValueError, match="TLS"):
        install_http2_protocol(tls_config)
