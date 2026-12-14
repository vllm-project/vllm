# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decompress zstd/Brotli HTTP request bodies before they reach the app."""

import io

import brotli
import zstandard
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024
_CHUNK_SIZE = 64 * 1024


class _BodyTooLarge(Exception):
    pass


class _InvalidBody(Exception):
    pass


class RequestDecompressionMiddleware:
    """Decode request bodies marked with `Content-Encoding: zstd` or `br`.

    Both the compressed input and the decoded output are capped at
    `max_body_bytes` so a small request cannot expand without bound.
    Requests with no `Content-Encoding` or with `identity` pass through unchanged.
    """

    def __init__(self, app, max_body_bytes: int | None = None):
        self.app = app
        if max_body_bytes is None:
            max_body_bytes = envs.VLLM_HTTP_MAX_REQUEST_BODY_SIZE
        # A zero limit means "unlimited" for the Rust frontend, but
        # decompression always needs a bound.
        self.max_body_bytes = max_body_bytes or _DEFAULT_MAX_BODY_BYTES

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        encoding = Headers(scope=scope).get("content-encoding", "")
        encoding = encoding.strip().lower()
        if not encoding or encoding == "identity":
            return await self.app(scope, receive, send)
        if encoding not in ("zstd", "br"):
            await self._reject(
                scope,
                receive,
                send,
                415,
                f"Unsupported Content-Encoding {encoding!r}; use zstd or br.",
            )
            return

        try:
            compressed = await self._read_body(receive)
            body = self._decompress(encoding, compressed)
        except _BodyTooLarge:
            await self._reject(
                scope,
                receive,
                send,
                413,
                "Request body exceeds the decompression size limit.",
            )
            return
        except _InvalidBody:
            await self._reject(
                scope,
                receive,
                send,
                400,
                f"Invalid {encoding!r} request body.",
            )
            return

        headers = MutableHeaders(scope=scope)
        del headers["content-encoding"]
        headers["content-length"] = str(len(body))

        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            # After the decoded body has been delivered, fall through to the
            # original channel. A fabricated `http.disconnect` here would wake
            # disconnect listeners such as `listen_for_disconnect` and make
            # `@with_cancellation` cancel the handler while the client is still
            # waiting for its response.
            return await receive()

        await self.app(scope, replay, send)

    async def _read_body(self, receive) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                raise _InvalidBody
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > self.max_body_bytes:
                raise _BodyTooLarge
            chunks.append(chunk)
            if not message.get("more_body", False):
                return b"".join(chunks)

    def _decompress(self, encoding: str, compressed: bytes) -> bytes:
        if not compressed:
            raise _InvalidBody
        if encoding == "zstd":
            return self._decompress_zstd(compressed)
        return self._decompress_brotli(compressed)

    def _decompress_zstd(self, compressed: bytes) -> bytes:
        decompressor = zstandard.ZstdDecompressor()
        chunks: list[bytes] = []
        total = 0
        try:
            with decompressor.stream_reader(io.BytesIO(compressed)) as reader:
                while True:
                    chunk = reader.read(
                        min(_CHUNK_SIZE, self.max_body_bytes + 1 - total)
                    )
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > self.max_body_bytes:
                        raise _BodyTooLarge
                    chunks.append(chunk)
        except zstandard.ZstdError as err:
            raise _InvalidBody from err
        return b"".join(chunks)

    def _decompress_brotli(self, compressed: bytes) -> bytes:
        decompressor = brotli.Decompressor()
        chunks: list[bytes] = []
        total = 0
        try:
            for start in range(0, len(compressed), _CHUNK_SIZE):
                chunk = decompressor.process(
                    compressed[start : start + _CHUNK_SIZE],
                    output_buffer_limit=self.max_body_bytes + 1 - total,
                )
                total += len(chunk)
                if total > self.max_body_bytes:
                    raise _BodyTooLarge
                chunks.append(chunk)
            if not decompressor.is_finished():
                raise _InvalidBody
        except brotli.error as err:
            raise _InvalidBody from err
        return b"".join(chunks)

    @staticmethod
    async def _reject(scope, receive, send, status_code, message):
        response = JSONResponse(
            {"error": {"message": message, "type": "Bad Request", "code": status_code}},
            status_code=status_code,
        )
        await response(scope, receive, send)
