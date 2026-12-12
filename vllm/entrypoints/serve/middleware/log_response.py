# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import suppress

from fastapi import Request
from starlette.concurrency import iterate_in_threadpool
from starlette.types import Message

from vllm.logger import init_logger

logger = init_logger(__name__)
_MAX_LOGGED_STREAM_CHARS = 2048
_MAX_SSE_LOG_LINE_BYTES = 64 * 1024


class SSEDecoder:
    """Collect a bounded text preview for SSE debug logging."""

    def __init__(self):
        self._line = bytearray()
        self._preview = ""

    def _iter_data_lines(self, chunk: bytes) -> Iterator[bytes]:
        start = 0
        while start < len(chunk):
            newline = chunk.find(b"\n", start)
            end = len(chunk) if newline < 0 else newline
            if len(self._line) + end - start > _MAX_SSE_LOG_LINE_BYTES:
                raise ValueError("SSE line exceeds the logging limit")
            self._line.extend(chunk[start:end])
            if newline < 0:
                return
            if self._line.startswith(b"data:"):
                yield bytes(self._line[5:]).strip()
            self._line.clear()
            start = newline + 1

    def feed(self, chunk: bytes) -> bool:
        """Collect a text preview and report whether the stream sent `[DONE]`."""
        for data in self._iter_data_lines(chunk):
            if data == b"[DONE]":
                return True
            remaining = _MAX_LOGGED_STREAM_CHARS + 1 - len(self._preview)
            if remaining and data:
                self._preview += _extract_content_from_chunk(data)[:remaining]
        return False

    def get_content_preview(self) -> str:
        """Get the content preview."""
        if len(self._preview) > _MAX_LOGGED_STREAM_CHARS:
            return self._preview[:_MAX_LOGGED_STREAM_CHARS] + "...[truncated]"
        return self._preview


def _extract_content_from_chunk(data: bytes) -> str:
    """Extract text from the first chat or completion choice."""
    try:
        chunk = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return ""

    if not isinstance(chunk, dict):
        return ""
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""

    choice = choices[0]
    match chunk.get("object"):
        case "chat.completion.chunk":
            delta = choice.get("delta")
            content = delta.get("content") if isinstance(delta, dict) else None
        case "text_completion":
            content = choice.get("text")
        case _:
            return ""
    return content if isinstance(content, str) else ""


async def _log_streaming_response(
    body: AsyncIterator[bytes | memoryview | Message],
) -> AsyncGenerator[bytes | memoryview | Message, None]:
    """Forward SSE chunks as they arrive and log a preview."""
    decoder: SSEDecoder | None = SSEDecoder()
    chunk_count = 0

    try:
        async for chunk in body:
            yield chunk
            if decoder is None:
                continue
            chunk_count += 1
            try:
                if chunk_count == 1:
                    logger.info("response_body={streaming_started}")
                if isinstance(chunk, (bytes, memoryview)) and decoder.feed(
                    bytes(chunk)
                ):
                    content = decoder.get_content_preview()
                    if content:
                        logger.info(
                            "response_body={streaming_complete: content=%r, chunks=%d}",
                            content,
                            chunk_count,
                        )
                    else:
                        logger.info(
                            "response_body={streaming_complete: no_content, chunks=%d}",
                            chunk_count,
                        )
                    decoder = None
            except Exception:
                decoder = None
                with suppress(Exception):
                    logger.debug("Stopped logging SSE response", exc_info=True)
    finally:
        if close := getattr(body, "aclose", None):
            await close()

    if chunk_count == 0:
        with suppress(Exception):
            logger.info("response_body={<empty>}")


def _log_non_streaming_response(response_body: list) -> None:
    """Log non-streaming response."""
    try:
        decoded_body = response_body[0].decode()
        logger.info("response_body={%s}", decoded_body)
    except UnicodeDecodeError:
        logger.info("response_body={<binary_data>}")


async def log_response(request: Request, call_next):
    response = await call_next(request)
    media_type = response.headers.get("content-type", "").partition(";")[0]
    if media_type.strip().lower() == "text/event-stream":
        response.body_iterator = _log_streaming_response(response.body_iterator)
        return response

    response_body = [section async for section in response.body_iterator]
    response.body_iterator = iterate_in_threadpool(iter(response_body))

    if response_body:
        _log_non_streaming_response(response_body)
    else:
        logger.info("response_body={<empty>}")
    return response
