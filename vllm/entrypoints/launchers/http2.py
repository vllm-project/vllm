# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve HTTP/1.1 and HTTP/2 cleartext (h2c) on the same uvicorn listener.

uvicorn only implements HTTP/1.1. This module provides an asyncio protocol
that sniffs the first bytes of each connection: an HTTP/2 client preface takes
the h2c ASGI path, while everything else is delegated unchanged to the
original uvicorn protocol. The h2c path uses the `h2` state machine and
reuses the uvicorn `config`/`server_state`/`app_state` objects passed to
the protocol constructor, so vLLM's pre-bound sockets, `peer_loads`
accounting, lifespan state, and graceful shutdown keep working.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from functools import partial
from typing import Any
from urllib.parse import quote, unquote

import h2.config
import h2.connection
import h2.events
import h2.exceptions

H2C_PREFACE = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"
# Cap the bytes buffered while looking for the end of an HTTP/1.1 header block.
MAX_SNIFF_HEADER_BYTES = 64 * 1024
_SNIFF_TIMEOUT_FALLBACK_SEC = 5.0

_MODE_PENDING = "pending"
_MODE_HTTP1 = "http1"
_MODE_H2 = "h2"

REQUEST_END = object()
REQUEST_DISCONNECT = object()

_FORBIDDEN_RESPONSE_HEADERS = frozenset(
    {
        b"connection",
        b"keep-alive",
        b"proxy-connection",
        b"transfer-encoding",
        b"upgrade",
    }
)
_H2C_UPGRADE_STRIP_TOKENS = frozenset({b"upgrade", b"http2-settings"})

_SERVICE_UNAVAILABLE_BODY = b'{"detail":"Service Unavailable"}'


def _header_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, memoryview):
        return value.tobytes()
    return str(value).encode("latin-1")


def _get_remote_addr(transport: asyncio.Transport) -> tuple[str, int] | None:
    sock = transport.get_extra_info("socket")
    if sock is not None:
        try:
            info = sock.getpeername()
            if isinstance(info, tuple) and len(info) >= 2:
                return str(info[0]), int(info[1])
            return None
        except OSError:
            return None
    info = transport.get_extra_info("peername")
    if isinstance(info, (list, tuple)) and len(info) >= 2:
        return str(info[0]), int(info[1])
    return None


def _get_local_addr(transport: asyncio.Transport) -> tuple[str, int] | None:
    sock = transport.get_extra_info("socket")
    if sock is not None:
        try:
            info = sock.getsockname()
            if isinstance(info, tuple) and len(info) >= 2:
                return str(info[0]), int(info[1])
            return None
        except OSError:
            return None
    info = transport.get_extra_info("sockname")
    if isinstance(info, (list, tuple)) and len(info) >= 2:
        return str(info[0]), int(info[1])
    return None


def _is_ssl(transport: asyncio.Transport) -> bool:
    return bool(
        transport.get_extra_info("sslcontext") or transport.get_extra_info("ssl_object")
    )


def _client_addr(scope: dict[str, Any]) -> str:
    client = scope.get("client")
    if not client:
        return ""
    return f"{client[0]}:{client[1]}"


def _path_with_query_string(scope: dict[str, Any]) -> str:
    path = quote(scope["path"])
    query = scope["query_string"]
    if query:
        return f"{path}?{query.decode('ascii')}"
    return path


def _find_header_end(buffer: bytes) -> int | None:
    """Return the index just after the HTTP/1.1 header terminator."""
    end = buffer.find(b"\r\n\r\n")
    if end == -1:
        return None
    return end + 4


def _sanitize_h2c_upgrade_headers(head: bytes) -> bytes:
    """Turn an HTTP/1.1 h2c upgrade request into a plain HTTP/1.1 request.

    RFC 9113 removed the HTTP/1.1 Upgrade to h2c handshake, and uvicorn/h11
    treats a request carrying `Connection: Upgrade` as bodyless, which drops
    POST bodies, for example from JDK HttpClient's default cleartext HTTP/2 mode.
    We decline the upgrade and serve the request as HTTP/1.1 with the body
    preserved by removing only the h2c upgrade headers. WebSocket upgrades are
    left untouched.
    """
    if not head.endswith(b"\r\n\r\n"):
        return head
    lines = head[:-4].split(b"\r\n")
    if not lines:
        return head
    parsed: list[tuple[bytes, bytes | None, bytes | None]] = []
    has_h2c_upgrade = False
    for line in lines[1:]:
        if b":" not in line:
            parsed.append((line, None, None))
            continue
        name_raw, value = line.split(b":", 1)
        name = name_raw.strip().lower()
        parsed.append((name_raw, name, value))
        stripped = value.strip().lower()
        if name == b"http2-settings" or name == b"upgrade" and stripped == b"h2c":
            has_h2c_upgrade = True
    if not has_h2c_upgrade:
        return head

    rebuilt = [lines[0]]
    for raw, name, value in parsed:
        if name is None or value is None:
            rebuilt.append(raw)
            continue
        if name == b"http2-settings":
            continue
        if name == b"upgrade" and value.strip().lower() == b"h2c":
            continue
        if name == b"connection":
            tokens = [token.strip() for token in value.split(b",") if token.strip()]
            kept = [
                token
                for token in tokens
                if token.lower() not in _H2C_UPGRADE_STRIP_TOKENS
            ]
            if not kept:
                continue
            rebuilt.append(raw + b": " + b", ".join(kept))
            continue
        rebuilt.append(raw + b":" + value)
    return b"\r\n".join(rebuilt) + b"\r\n\r\n"


@dataclass
class _H2Stream:
    protocol: Any
    stream_id: int
    scope: dict[str, Any]
    method: str
    receive_queue: deque[Any] = field(default_factory=deque)
    receive_event: asyncio.Event = field(default_factory=asyncio.Event)
    disconnected: bool = False
    body_end_delivered: bool = False
    response_started: bool = False
    response_complete: bool = False
    finalized: bool = False
    task: asyncio.Task[Any] | None = None


class H2CProtocol(asyncio.Protocol):
    """Server-side HTTP/2 cleartext protocol speaking ASGI.

    The protocol keeps uvicorn's shared state contract: one entry per TCP
    connection in `server_state.connections`, one task per ASGI request in
    `server_state.tasks`, and the `shutdown()` hook used by `Server.shutdown`.
    """

    def __init__(
        self,
        config: Any,
        server_state: Any,
        app_state: dict[str, Any],
        _loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        if not getattr(config, "loaded", True):
            config.load()
        self.config = config
        self.app = config.loaded_app
        self.app_state = app_state
        self.server_state = server_state
        self.connections = server_state.connections
        self.tasks = server_state.tasks
        self.loop = _loop or asyncio.get_event_loop()
        self.logger = logging.getLogger("uvicorn.error")
        self.access_logger = logging.getLogger("uvicorn.access")
        self.access_log = self.access_logger.hasHandlers()
        self.root_path = getattr(config, "root_path", "") or ""
        self.limit_concurrency = getattr(config, "limit_concurrency", None)
        self.timeout_keep_alive = getattr(config, "timeout_keep_alive", 5)
        self.asgi_version = getattr(config, "asgi_version", "3.0")
        self.transport: asyncio.Transport | None = None
        self._server: tuple[str, int] | None = None
        self._client: tuple[str, int] | None = None
        self._scheme = "http"
        self._conn = h2.connection.H2Connection(
            h2.config.H2Configuration(client_side=False)
        )
        self._streams: dict[int, _H2Stream] = {}
        self._window_event = asyncio.Event()
        self._write_event = asyncio.Event()
        self._write_event.set()
        self._write_paused = False
        self._idle_handle: asyncio.TimerHandle | None = None
        self._going_away = False
        self._closed = False

    # asyncio.Protocol / uvicorn lifecycle ---------------------------------
    def connection_made(self, transport: asyncio.Transport) -> None:
        self.transport = transport
        self.connections.add(self)
        self._server = _get_local_addr(transport)
        self._client = _get_remote_addr(transport)
        self._scheme = "https" if _is_ssl(transport) else "http"
        try:
            self._conn.initiate_connection()
            self._flush()
        except Exception:
            self.logger.exception("Failed to initiate HTTP/2 connection")
            self._close_transport()

    def connection_lost(self, exc: Exception | None) -> None:
        self._closed = True
        self._cancel_idle_timeout()
        self.connections.discard(self)
        self._window_event.set()
        self._write_event.set()
        for stream in list(self._streams.values()):
            self._mark_disconnected(stream)
        self.transport = None

    def eof_received(self) -> bool | None:
        return None

    def data_received(self, data: bytes) -> None:
        if self._closed or self.transport is None:
            return
        try:
            events = self._conn.receive_data(data)
        except h2.exceptions.ProtocolError as exc:
            self.logger.warning("Invalid HTTP/2 data from %s: %s", self._client, exc)
            self._flush()
            self._close_transport()
            return
        for event in events:
            try:
                self._handle_event(event)
            except Exception:
                self.logger.exception(
                    "Error handling HTTP/2 event %s", type(event).__name__
                )
        self._flush()

    def pause_writing(self) -> None:
        self._write_paused = True
        self._write_event.clear()

    def resume_writing(self) -> None:
        self._write_paused = False
        self._write_event.set()

    def shutdown(self) -> None:
        """Start graceful shutdown the way uvicorn's Server.shutdown expects."""
        if self._closed:
            return
        self._going_away = True
        self._cancel_idle_timeout()
        try:
            self._conn.close_connection()
            self._flush()
        except h2.exceptions.H2Error:
            pass
        self._window_event.set()
        self._write_event.set()
        if not self._streams:
            self._close_transport()

    # Event dispatch --------------------------------------------------------
    def _handle_event(self, event: Any) -> None:
        if isinstance(event, h2.events.RequestReceived):
            self._handle_request_received(event)
        elif isinstance(event, h2.events.DataReceived):
            self._handle_data_received(event)
        elif isinstance(event, h2.events.StreamEnded):
            stream = self._streams.get(event.stream_id)
            if stream is not None:
                stream.receive_queue.append(REQUEST_END)
                stream.receive_event.set()
        elif isinstance(event, h2.events.StreamReset):
            stream = self._streams.get(event.stream_id)
            if stream is not None:
                self._mark_disconnected(stream)
        elif isinstance(event, h2.events.WindowUpdated):
            self._window_event.set()
        elif isinstance(event, h2.events.ConnectionTerminated):
            self._closed = True
            self._window_event.set()
            self._write_event.set()
            for stream in list(self._streams.values()):
                self._mark_disconnected(stream)
            self._close_transport()

    def _handle_request_received(self, event: Any) -> None:
        method = ""
        raw_path = b""
        authority: bytes | None = None
        headers: list[tuple[bytes, bytes]] = []
        for name, value in event.headers:
            name_b = _header_bytes(name).lower()
            value_b = _header_bytes(value)
            if name_b == b":method":
                method = value_b.decode("ascii", errors="replace")
            elif name_b == b":path":
                raw_path = value_b
            elif name_b == b":authority":
                authority = value_b
            elif name_b.startswith(b":"):
                continue
            else:
                headers.append((name_b, value_b))
        if authority is not None and not any(name == b"host" for name, _ in headers):
            headers.insert(0, (b"host", authority))
        if event.stream_id in self._streams:
            return
        if self._going_away:
            self._reset_stream(event.stream_id, h2.exceptions.ErrorCodes.REFUSED_STREAM)
            return
        if method == "CONNECT" or not method or not raw_path:
            self._reset_stream(event.stream_id, h2.exceptions.ErrorCodes.PROTOCOL_ERROR)
            return

        try:
            scope = self._build_scope(method, raw_path, headers)
        except UnicodeDecodeError:
            self._reset_stream(event.stream_id, h2.exceptions.ErrorCodes.PROTOCOL_ERROR)
            return
        app: Any = self.app
        if self.limit_concurrency is not None and (
            len(self.connections) >= self.limit_concurrency
            or len(self.tasks) >= self.limit_concurrency
        ):
            self.logger.warning("Exceeded concurrency limit.")
            app = self._service_unavailable
        stream = _H2Stream(
            protocol=self, stream_id=event.stream_id, scope=scope, method=method
        )
        self._streams[event.stream_id] = stream
        self._cancel_idle_timeout()
        task = self.loop.create_task(self._run_asgi(stream, app))
        stream.task = task
        task.add_done_callback(self.tasks.discard)
        task.add_done_callback(partial(self._on_task_done, stream))
        self.tasks.add(task)

    def _build_scope(
        self, method: str, raw_path_bytes: bytes, headers: list[tuple[bytes, bytes]]
    ) -> dict[str, Any]:
        raw_path, _, query_string = raw_path_bytes.partition(b"?")
        path = unquote(raw_path.decode("ascii"))
        full_path = self.root_path + path
        full_raw_path = self.root_path.encode("ascii") + raw_path
        return {
            "type": "http",
            "asgi": {"version": self.asgi_version, "spec_version": "2.3"},
            "http_version": "2",
            "server": self._server,
            "client": self._client,
            "scheme": self._scheme,
            "method": method,
            "root_path": self.root_path,
            "path": full_path,
            "raw_path": full_raw_path,
            "query_string": query_string,
            "headers": headers,
            "state": dict(self.app_state or {}),
        }

    def _handle_data_received(self, event: Any) -> None:
        stream = self._streams.get(event.stream_id)
        if stream is None or stream.disconnected:
            self._acknowledge_raw(event.flow_controlled_length, event.stream_id)
            return
        if event.data:
            stream.receive_queue.append((event.data, event.flow_controlled_length))
        elif event.flow_controlled_length:
            self._acknowledge_raw(event.flow_controlled_length, event.stream_id)
        stream.receive_event.set()

    # ASGI execution --------------------------------------------------------
    async def _run_asgi(self, stream: _H2Stream, app: Any) -> None:
        try:
            result = await app(
                stream.scope,
                partial(self._receive, stream),
                partial(self._send, stream),
            )
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            self.logger.error("Exception in ASGI application\n", exc_info=exc)
            await self._handle_app_failure(stream)
            return
        else:
            if result is not None:
                self.logger.error(
                    "ASGI callable should return None, but returned '%s'.", result
                )
                self._fail_unfinished_stream(stream)
            elif not stream.response_started and not stream.disconnected:
                self.logger.error("ASGI callable returned without starting response.")
                await self._send_500(stream)
            elif not stream.response_complete and not stream.disconnected:
                self.logger.error("ASGI callable returned without completing response.")
                self._fail_unfinished_stream(stream)
        finally:
            if stream.response_complete:
                self._finish_stream(stream)
            elif stream.disconnected:
                self._drop_stream(stream)

    async def _handle_app_failure(self, stream: _H2Stream) -> None:
        if stream.disconnected:
            return
        if not stream.response_started:
            await self._send_500(stream)
        else:
            self._fail_unfinished_stream(stream)

    def _fail_unfinished_stream(self, stream: _H2Stream) -> None:
        if stream.response_complete or stream.finalized:
            return
        if not stream.disconnected:
            self._reset_stream(
                stream.stream_id, h2.exceptions.ErrorCodes.INTERNAL_ERROR
            )
        stream.disconnected = True
        self._drop_stream(stream)

    async def _send_500(self, stream: _H2Stream) -> None:
        await self._send(
            stream,
            {
                "type": "http.response.start",
                "status": 500,
                "headers": [(b"content-type", b"text/plain; charset=utf-8")],
            },
        )
        await self._send(
            stream,
            {
                "type": "http.response.body",
                "body": b"Internal Server Error",
                "more_body": False,
            },
        )

    @staticmethod
    async def _service_unavailable(
        scope: dict[str, Any], receive: Any, send: Any
    ) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 503,
                "headers": [
                    (b"content-type", b"application/json"),
                    (
                        b"content-length",
                        str(len(_SERVICE_UNAVAILABLE_BODY)).encode("ascii"),
                    ),
                ],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": _SERVICE_UNAVAILABLE_BODY,
                "more_body": False,
            }
        )

    def _on_task_done(self, stream: _H2Stream, task: asyncio.Task[Any]) -> None:
        if stream.response_complete:
            self._finish_stream(stream)
        elif not stream.disconnected and not self._closed:
            try:
                self._fail_unfinished_stream(stream)
            except Exception:
                self.logger.exception(
                    "Failed to clean up HTTP/2 stream %s", stream.stream_id
                )
        else:
            self._drop_stream(stream)
        if self._going_away and not self._streams and not self._closed:
            self._close_transport()

    # ASGI receive/send -----------------------------------------------------
    async def _receive(self, stream: _H2Stream) -> dict[str, Any]:
        while True:
            if stream.disconnected or stream.response_complete:
                return {"type": "http.disconnect"}
            if stream.receive_queue:
                item = stream.receive_queue.popleft()
                if item is REQUEST_DISCONNECT:
                    return {"type": "http.disconnect"}
                if item is REQUEST_END:
                    stream.body_end_delivered = True
                    return {"type": "http.request", "body": b"", "more_body": False}
                data, flow_len = item
                more_body = True
                if stream.receive_queue and stream.receive_queue[0] is REQUEST_END:
                    stream.receive_queue.popleft()
                    stream.body_end_delivered = True
                    more_body = False
                self._acknowledge_raw(flow_len, stream.stream_id)
                return {"type": "http.request", "body": data, "more_body": more_body}
            if stream.body_end_delivered:
                stream.receive_event.clear()
                await stream.receive_event.wait()
                continue
            stream.receive_event.clear()
            await stream.receive_event.wait()

    async def _send(self, stream: _H2Stream, message: dict[str, Any]) -> None:
        message_type = message["type"]
        if stream.response_complete:
            raise RuntimeError(
                f"Unexpected ASGI message '{message_type}' sent, "
                "after response already completed."
            )
        if stream.disconnected:
            return
        if not stream.response_started:
            if message_type != "http.response.start":
                raise RuntimeError(
                    "Expected ASGI message 'http.response.start', "
                    f"but got '{message_type}'."
                )
            self._send_response_start(stream, message)
        elif message_type != "http.response.body":
            raise RuntimeError(
                f"Expected ASGI message 'http.response.body', but got '{message_type}'."
            )
        else:
            body = message.get("body", b"") or b""
            if stream.scope["method"] == "HEAD":
                body = b""
            more_body = bool(message.get("more_body", False))
            await self._send_data(stream, body, end_stream=not more_body)
            if not more_body:
                stream.response_complete = True
                self._finish_stream(stream)

    def _send_response_start(self, stream: _H2Stream, message: dict[str, Any]) -> None:
        status = int(message["status"])
        headers: list[tuple[bytes, bytes]] = [(b":status", str(status).encode("ascii"))]
        default_headers = getattr(self.server_state, "default_headers", None) or []
        for name, value in list(default_headers) + list(message.get("headers") or []):
            name_b = _header_bytes(name).lower()
            if name_b in _FORBIDDEN_RESPONSE_HEADERS or name_b == b":status":
                continue
            headers.append((name_b, _header_bytes(value)))
        try:
            self._conn.send_headers(stream.stream_id, headers, end_stream=False)
        except h2.exceptions.H2Error:
            stream.disconnected = True
            return
        stream.response_started = True
        if self.access_log:
            self.access_logger.info(
                '%s - "%s %s HTTP/%s" %d',
                _client_addr(stream.scope),
                stream.scope["method"],
                _path_with_query_string(stream.scope),
                stream.scope["http_version"],
                status,
            )
        self._flush()

    async def _send_data(
        self, stream: _H2Stream, body: bytes, *, end_stream: bool
    ) -> None:
        if body:
            view = memoryview(body)
            while view:
                await self._wait_for_send_capacity(stream)
                if stream.disconnected or self._closed or self.transport is None:
                    return
                try:
                    window = self._conn.local_flow_control_window(stream.stream_id)
                except h2.exceptions.H2Error:
                    stream.disconnected = True
                    return
                if window <= 0:
                    continue
                max_frame = int(getattr(self._conn, "max_outbound_frame_size", 16384))
                size = min(len(view), window, max_frame)
                final = end_stream and size == len(view)
                try:
                    self._conn.send_data(
                        stream.stream_id, bytes(view[:size]), end_stream=final
                    )
                except h2.exceptions.H2Error:
                    stream.disconnected = True
                    return
                view = view[size:]
                self._flush()
            return
        if end_stream and not self._closed:
            try:
                self._conn.send_data(stream.stream_id, b"", end_stream=True)
            except h2.exceptions.H2Error:
                stream.disconnected = True
                return
            self._flush()

    async def _wait_for_send_capacity(self, stream: _H2Stream) -> None:
        while (
            not stream.disconnected and not self._closed and self.transport is not None
        ):
            if self._write_paused:
                self._write_event.clear()
                await self._write_event.wait()
                continue
            try:
                window = self._conn.local_flow_control_window(stream.stream_id)
            except h2.exceptions.H2Error:
                stream.disconnected = True
                return
            if window > 0:
                return
            self._window_event.clear()
            await self._window_event.wait()

    # Stream / connection cleanup ------------------------------------------
    def _acknowledge_raw(self, flow_len: int, stream_id: int) -> None:
        if not flow_len or self._closed:
            return
        try:
            self._conn.acknowledge_received_data(flow_len, stream_id)
        except h2.exceptions.H2Error:
            return
        self._flush()

    def _reset_stream(self, stream_id: int, error_code: int) -> None:
        try:
            self._conn.reset_stream(stream_id, error_code=error_code)
            self._flush()
        except h2.exceptions.H2Error:
            pass

    def _mark_disconnected(self, stream: _H2Stream) -> None:
        stream.disconnected = True
        stream.receive_queue.append(REQUEST_DISCONNECT)
        stream.receive_event.set()
        self._window_event.set()
        self._write_event.set()

    def _finish_stream(self, stream: _H2Stream) -> None:
        if stream.finalized:
            return
        stream.finalized = True
        self._drop_stream(stream)
        self.server_state.total_requests = (
            getattr(self.server_state, "total_requests", 0) + 1
        )
        stream.receive_event.set()
        if self._going_away:
            if not self._streams and not self._closed:
                self._close_transport()
        else:
            self._schedule_idle_timeout()

    def _drop_stream(self, stream: _H2Stream) -> None:
        if self._streams.get(stream.stream_id) is stream:
            del self._streams[stream.stream_id]
        stream.receive_event.set()

    # Idle keep-alive -------------------------------------------------------
    def _schedule_idle_timeout(self) -> None:
        self._cancel_idle_timeout()
        timeout = self.timeout_keep_alive
        if not timeout or timeout <= 0 or self._closed or self._going_away:
            return
        self._idle_handle = self.loop.call_later(float(timeout), self._idle_timeout)

    def _cancel_idle_timeout(self) -> None:
        if self._idle_handle is not None:
            self._idle_handle.cancel()
            self._idle_handle = None

    def _idle_timeout(self) -> None:
        self._idle_handle = None
        if self._closed or self._streams:
            return
        try:
            self._conn.close_connection()
            self._flush()
        except h2.exceptions.H2Error:
            pass
        self._close_transport()

    def _flush(self) -> None:
        if self.transport is None or self._closed:
            return
        try:
            data = self._conn.data_to_send()
            if data:
                self.transport.write(data)
        except Exception:
            self.logger.exception("Failed to write HTTP/2 data")

    def _close_transport(self) -> None:
        transport = self.transport
        if transport is not None and not transport.is_closing():
            transport.close()


class Http2SniffingProtocol(asyncio.Protocol):
    """Accept h2c prior knowledge and HTTP/1.1 on the same cleartext listener.

    The first bytes select the protocol. HTTP/1.1 connections reuse the
    original uvicorn protocol instance so its parsing, timeouts, access logs,
    WebSocket upgrade, and shutdown logic are unchanged. Only h2c upgrade
    headers on HTTP/1.1 requests are stripped to avoid the known uvicorn body
    loss when a client sends `Upgrade: h2c`.
    """

    def __init__(self, original_protocol_class: Any, *args: Any, **kwargs: Any) -> None:
        self._original_protocol_class = original_protocol_class
        self._protocol_args = args
        self._protocol_kwargs = kwargs
        self._config = kwargs.get("config", args[0] if args else None)
        self._server_state = kwargs.get(
            "server_state", args[1] if len(args) > 1 else None
        )
        self._app_state = kwargs.get("app_state", args[2] if len(args) > 2 else None)
        self._loop = kwargs.get("_loop", args[3] if len(args) > 3 else None)
        self._transport: asyncio.Transport | None = None
        self._delegate: Any = None
        self._mode = _MODE_PENDING
        self._buffer = b""
        self._sniff_timer: asyncio.TimerHandle | None = None
        self._connections = getattr(self._server_state, "connections", None)

    def connection_made(self, transport: asyncio.Transport) -> None:
        self._transport = transport
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        if self._connections is not None:
            self._connections.add(self)
        timeout = getattr(
            self._config, "timeout_keep_alive", _SNIFF_TIMEOUT_FALLBACK_SEC
        )
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            timeout = _SNIFF_TIMEOUT_FALLBACK_SEC
        self._sniff_timer = self._loop.call_later(
            float(timeout), self._on_sniff_timeout
        )

    def _cancel_sniff_timer(self) -> None:
        if self._sniff_timer is not None:
            self._sniff_timer.cancel()
            self._sniff_timer = None

    def _on_sniff_timeout(self) -> None:
        self._sniff_timer = None
        if self._mode != _MODE_PENDING:
            return
        buffered = self._buffer
        self._buffer = b""
        if buffered:
            self._start_http1(self._prepare_http1_bytes(buffered))
        else:
            self._start_http1(b"")

    def _prepare_http1_bytes(self, data: bytes) -> bytes:
        end = _find_header_end(data)
        if end is None:
            return data
        head = _sanitize_h2c_upgrade_headers(data[:end])
        return head + data[end:]

    def data_received(self, data: bytes) -> None:
        if self._mode == _MODE_HTTP1:
            self._delegate.data_received(data)
            return
        if self._mode == _MODE_H2:
            self._delegate.data_received(data)
            return
        self._buffer += data
        if self._buffer.startswith(H2C_PREFACE):
            self._start_h2()
            return
        if len(self._buffer) < len(H2C_PREFACE) and H2C_PREFACE.startswith(
            self._buffer
        ):
            return
        if (
            _find_header_end(self._buffer) is None
            and len(self._buffer) <= MAX_SNIFF_HEADER_BYTES
        ):
            return
        buffered = self._buffer
        self._buffer = b""
        self._start_http1(self._prepare_http1_bytes(buffered))

    def _start_http1(self, data: bytes) -> None:
        self._cancel_sniff_timer()
        self._mode = _MODE_HTTP1
        if self._connections is not None:
            self._connections.discard(self)
        inner = self._original_protocol_class(
            *self._protocol_args, **self._protocol_kwargs
        )
        self._delegate = inner
        inner.connection_made(self._transport)
        if data:
            inner.data_received(data)

    def _start_h2(self) -> None:
        self._cancel_sniff_timer()
        self._mode = _MODE_H2
        if self._connections is not None:
            self._connections.discard(self)
        protocol = H2CProtocol(
            config=self._config,
            server_state=self._server_state,
            app_state=self._app_state,
            _loop=self._loop,
        )
        self._delegate = protocol
        buffered = self._buffer
        self._buffer = b""
        protocol.connection_made(self._transport)
        if buffered:
            protocol.data_received(buffered)

    def eof_received(self) -> bool | None:
        if self._mode == _MODE_PENDING:
            buffered = self._buffer
            self._buffer = b""
            self._start_http1(self._prepare_http1_bytes(buffered))
        if self._delegate is not None:
            return self._delegate.eof_received()
        return None

    def connection_lost(self, exc: Exception | None) -> None:
        self._cancel_sniff_timer()
        if self._connections is not None:
            self._connections.discard(self)
        delegate = self._delegate
        self._delegate = None
        self._transport = None
        if delegate is not None:
            delegate.connection_lost(exc)

    def pause_writing(self) -> None:
        if self._delegate is not None:
            self._delegate.pause_writing()

    def resume_writing(self) -> None:
        if self._delegate is not None:
            self._delegate.resume_writing()

    def shutdown(self) -> None:
        if self._mode != _MODE_PENDING and self._delegate is not None:
            delegate_shutdown = getattr(self._delegate, "shutdown", None)
            if callable(delegate_shutdown):
                delegate_shutdown()
                return
        transport = self._transport
        if transport is not None and not transport.is_closing():
            transport.close()


def make_http2_protocol_factory(original_protocol_class: Any) -> Any:
    """Wrap an ASGI protocol class so each connection can negotiate h2c/HTTP1.1."""

    def http2_protocol_factory(*args: Any, **kwargs: Any) -> Http2SniffingProtocol:
        return Http2SniffingProtocol(original_protocol_class, *args, **kwargs)

    http2_protocol_factory._vllm_http2_wrapper = True  # type: ignore[attr-defined]
    http2_protocol_factory._vllm_original_protocol_class = (  # type: ignore[attr-defined]
        original_protocol_class
    )
    return http2_protocol_factory


def install_http2_protocol(config: Any) -> bool:
    """Install the h2c/HTTP1.1 sniffing protocol on a loaded uvicorn config.

    Returns True when `config.http_protocol_class` was replaced. Raises
    ValueError when TLS is configured, because only cleartext h2c is supported.
    """
    if getattr(config, "ssl", None) is not None:
        raise ValueError(
            "--http2 supports HTTP/2 cleartext (h2c) only; "
            "TLS/ALPN HTTP/2 is not supported"
        )
    original = getattr(config, "http_protocol_class", None)
    if original is None or getattr(original, "_vllm_http2_wrapper", False):
        return False
    config.http_protocol_class = make_http2_protocol_factory(original)
    return True
