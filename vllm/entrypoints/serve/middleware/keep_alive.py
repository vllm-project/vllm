# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class KeepAliveHeaderMiddleware:
    """Announce the idle timeout in HTTP/1.1 responses that keep the connection
    open, so that clients can stop reusing it before the server closes it."""

    def __init__(self, app: ASGIApp, timeout: int) -> None:
        self.app = app
        self.value = f"timeout={timeout}"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["http_version"] != "1.1"
            or "close" in ",".join(Headers(scope=scope).getlist("connection")).lower()
        ):
            return await self.app(scope, receive, send)

        async def send_with_header(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])  # optional in ASGI
                headers = MutableHeaders(scope=message)
                if "connection" not in headers:
                    # RFC 9110, 7.6.1: Connection must name the other header.
                    headers["Connection"] = "keep-alive"
                    headers["Keep-Alive"] = self.value
            await send(message)

        await self.app(scope, receive, send_with_header)
