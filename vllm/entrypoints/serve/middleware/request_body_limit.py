# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from http import HTTPStatus

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from vllm import envs
from vllm.entrypoints.serve.exception_handling.error_response import (
    create_error_response,
)
from vllm.exceptions import GracefulHTTPError

_ANTHROPIC_MESSAGES_PREFIX = "/v1/messages"


class _RequestBodyTooLargeError(GracefulHTTPError):
    """Internal exception raised when a streamed HTTP body exceeds the limit."""

    def __init__(self, max_body_size: int) -> None:
        super().__init__(
            message=_format_body_limit_message(max_body_size),
            http_status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        )


def _format_body_limit_message(max_body_size: int) -> str:
    return f"Request body exceeds maximum allowed size of {max_body_size} bytes."


def _get_route_path(scope: Scope) -> str:
    path: str = scope.get("path", "")
    root_path: str = scope.get("root_path", "").rstrip("/")
    if not root_path:
        return path
    if path == root_path:
        return ""
    if path.startswith(f"{root_path}/"):
        return path[len(root_path) :]
    return path


def _is_anthropic_messages_path(url_path: str) -> bool:
    return url_path == _ANTHROPIC_MESSAGES_PREFIX or url_path.startswith(
        f"{_ANTHROPIC_MESSAGES_PREFIX}/"
    )


def resolve_http_max_request_body_size(cli_value: int | None) -> int | None:
    """Resolve the effective HTTP request body size limit for the Python frontend.

    Precedence mirrors `--api-key` and `--max-tokenize-tokens`:
    1. Explicit `--http-max-request-body-size` CLI argument (`0` disables).
    2. Explicit `VLLM_HTTP_MAX_REQUEST_BODY_SIZE` environment variable (`0` disables).
    3. Otherwise `None` (unlimited on the Python frontend for backward compatibility).
    """
    if cli_value is not None:
        if cli_value < 0:
            raise ValueError(
                "Error: --http-max-request-body-size must be a non-negative integer "
                "(0 disables the limit)."
            )
        return None if cli_value == 0 else cli_value

    if envs.is_set("VLLM_HTTP_MAX_REQUEST_BODY_SIZE"):
        env_value = envs.VLLM_HTTP_MAX_REQUEST_BODY_SIZE
        if env_value < 0:
            raise ValueError(
                "Error: VLLM_HTTP_MAX_REQUEST_BODY_SIZE must be a non-negative "
                "integer (0 disables the limit)."
            )
        return None if env_value == 0 else env_value

    return None


class RequestBodyLimitMiddleware:
    """Pure ASGI middleware that enforces a maximum HTTP request body size.

    Rejects oversized requests with HTTP 413 (Request Entity Too Large) both:
    1. Immediately on the fast path when `Content-Length` exceeds `max_body_size`
       (without reading any body bytes or invoking downstream handlers).
    2. Incrementally while streaming `http.request` chunks via a wrapped ASGI
       `receive`, covering `Transfer-Encoding: chunked` and understated
       `Content-Length` headers without buffering unbounded payloads in memory.

    Implemented as pure ASGI middleware (rather than `BaseHTTPMiddleware`) so
    streaming SSE responses pass through unbuffered.
    """

    def __init__(self, app: ASGIApp, max_body_size: int) -> None:
        if max_body_size <= 0:
            raise ValueError("max_body_size must be a positive integer")
        self.app = app
        self.max_body_size = max_body_size

    def _make_413_response(self, scope: Scope) -> JSONResponse:
        url_path = _get_route_path(scope)
        message = _format_body_limit_message(self.max_body_size)
        if _is_anthropic_messages_path(url_path):
            return JSONResponse(
                status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                content={
                    "type": "error",
                    "error": {
                        "type": "request_too_large",
                        "message": message,
                    },
                },
            )
        err = create_error_response(
            message=message,
            err_type=HTTPStatus.REQUEST_ENTITY_TOO_LARGE.phrase,
            status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        )
        return JSONResponse(
            status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            content=err.model_dump(),
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        for raw_length in headers.getlist("content-length"):
            try:
                content_length = int(raw_length.strip())
            except ValueError:
                continue
            if content_length > self.max_body_size:
                response = self._make_413_response(scope)
                await response(scope, receive, send)
                return

        bytes_received = 0
        limit_exceeded = False
        response_started = False

        async def limited_receive() -> Message:
            nonlocal bytes_received, limit_exceeded
            if limit_exceeded:
                raise _RequestBodyTooLargeError(self.max_body_size)
            message = await receive()
            if message["type"] == "http.request":
                bytes_received += len(message.get("body", b""))
                if bytes_received > self.max_body_size:
                    limit_exceeded = True
                    raise _RequestBodyTooLargeError(self.max_body_size)
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal response_started
            if limit_exceeded and not response_started:
                # Suppress any inner exception-handler response so we emit one
                # canonical 413 response (including Anthropic's error envelope).
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except _RequestBodyTooLargeError:
            if response_started:
                raise

        if limit_exceeded and not response_started:
            response = self._make_413_response(scope)
            await response(scope, receive, send)
