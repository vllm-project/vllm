# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from starlette.datastructures import URL, Headers
from starlette.middleware.cors import CORSMiddleware
from starlette.status import WS_1008_POLICY_VIOLATION
from starlette.types import Receive, Scope, Send
from starlette.websockets import WebSocketClose


def _is_same_origin(scope: Scope, headers: Headers, origin: str) -> bool:
    hosts = headers.getlist("host")
    if len(hosts) != 1:
        return False

    try:
        url = URL(scope=scope)
        host = url.hostname
        port = url.port
    except ValueError:
        return False

    # Starlette falls back to the server address when Host is invalid.
    if not host or url.netloc != hosts[0]:
        return False

    scheme = "https" if url.is_secure else "http"
    default_port = 443 if url.is_secure else 80
    if ":" in host:
        host = f"[{host}]"
    if port is not None and port != default_port:
        host = f"{host}:{port}"
    return origin == f"{scheme}://{host}"


class BrowserOriginMiddleware(CORSMiddleware):
    """Apply the configured browser origin policy to HTTP and WebSocket traffic."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            headers = Headers(scope=scope)
            origins = headers.getlist("origin")
            if origins and (
                len(origins) != 1
                or not (
                    self.is_allowed_origin(origins[0])
                    or _is_same_origin(scope, headers, origins[0])
                )
            ):
                await WebSocketClose(code=WS_1008_POLICY_VIOLATION)(
                    scope, receive, send
                )
                return

        await super().__call__(scope, receive, send)
