# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Awaitable
from http import HTTPStatus

import regex as re
from starlette._utils import get_route_path
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from vllm.entrypoints.serve.engine.protocol import ErrorInfo, ErrorResponse

_DRAINING_AVAILABLE_PATHS = frozenset(
    {
        "/health",
        "/ping",
        "/metrics",
        "/load",
        "/version",
        # Aborts end in-flight requests, so the drain finishes sooner.
        "/abort_requests",
        "/inference/v1/abort_requests",
    }
)
# Retrieving or cancelling a stored background response starts no engine work,
# and the drain is the client's last chance: the store lives in this process.
_DRAINING_AVAILABLE_PATTERN = re.compile(r"/v1/responses/[^/]+(?:/cancel)?")


class DrainingMiddleware:
    """Reject new HTTP requests with 503 once the server starts shutting down.

    Requests already being handled are not affected, and liveness, metrics, abort
    and stored-response routes stay available. `Connection: close` makes pooled
    clients drop the connection, so their retry reaches another replica.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    def __call__(self, scope: Scope, receive: Receive, send: Send) -> Awaitable[None]:
        if (
            scope["type"] != "http"
            or not getattr(scope["app"].state, "draining", False)
            or (path := get_route_path(scope)) in _DRAINING_AVAILABLE_PATHS
            or _DRAINING_AVAILABLE_PATTERN.fullmatch(path)
        ):
            return self.app(scope, receive, send)

        return self._reject(scope, receive, send)

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Closing a connection with unread request data resets it, and the
        # client may then never see the response. A client waiting for
        # `100 Continue` has sent no data, and reading would ask for it.
        if Headers(scope=scope).get("expect", "").lower() != "100-continue":
            message = await receive()
            while message["type"] == "http.request" and message.get("more_body"):
                message = await receive()

        status = HTTPStatus.SERVICE_UNAVAILABLE
        error = ErrorInfo(
            message="The server is shutting down.",
            type="ServiceUnavailableError",
            code=status.value,
        )
        response = JSONResponse(
            ErrorResponse(error=error).model_dump(),
            status_code=status.value,
            headers={"Connection": "close"},
        )
        await response(scope, receive, send)
