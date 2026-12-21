# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SSE keep-alive comments for idle streaming responses.

Reverse proxies and tunnels (Cloudflare Tunnel, NGINX `proxy_read_timeout`,
AWS ALB, ...) can close a streaming connection when no bytes are sent for a
while. That happens while a request is queued, during prefill, or in gaps
between tokens. `with_sse_keep_alive` wraps the final SSE generator and emits
a comment line (`": keep-alive\\n\\n"`) whenever it has been idle for
`interval` seconds. Comments are ignored by SSE-compliant clients but still
count as bytes for proxy read-timeout logic.
"""

import asyncio
import contextlib
from collections.abc import AsyncGenerator

from anyio import CancelScope
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from vllm.v1.engine.admission_control import AdmissionReleasingStream

SSE_KEEP_ALIVE_COMMENT = ": keep-alive\n\n"


def with_sse_keep_alive(
    generator: AsyncGenerator[str, None],
    interval: float,
) -> AsyncGenerator[str, None]:
    """Emit an SSE keep-alive comment when `generator` is idle.

    A non-positive or non-finite `interval` returns `generator` unchanged,
    so the default path has no overhead. Otherwise a keep-alive comment is
    yielded whenever no chunk arrives within `interval` seconds.
    """
    if not 0 < interval < float("inf"):
        return generator
    return _keep_alive_stream(generator, interval)


async def _keep_alive_stream(
    generator: AsyncGenerator[str, None],
    interval: float,
) -> AsyncGenerator[str, None]:
    # A single retained ``anext()`` task advances the generator; asyncio forbids
    # concurrent ``__anext__`` calls, and ``wait_for`` would cancel the task
    # mid-advance on timeout. ``asyncio.wait`` observes both outcomes without
    # cancelling the pending advance.
    next_task: asyncio.Task[str] = asyncio.create_task(anext(generator))
    try:
        while True:
            done, _ = await asyncio.wait({next_task}, timeout=interval)
            if not done:
                yield SSE_KEEP_ALIVE_COMMENT
                continue
            try:
                chunk = next_task.result()
            except StopAsyncIteration:
                return
            yield chunk
            next_task = asyncio.create_task(anext(generator))
    finally:
        next_task.cancel()
        # The task outcome was already handled in the loop; suppress so cleanup
        # never corrupts it (matching ``merge_async_iterators``).
        with contextlib.suppress(BaseException):
            await next_task
        # Close the upstream generator so its cleanup runs deterministically.
        with contextlib.suppress(BaseException):
            await generator.aclose()


class ClosingStreamingResponse(StreamingResponse):
    """StreamingResponse that deterministically closes its stream on ASGI exit.

    Starlette's stock `StreamingResponse` can exit without closing its body
    iterator when the client disconnects during `http.response.start` or while
    suspended in `send()` (see also `_DiarizedStreamingResponse`). Closing
    both the outer SSE generator and the underlying `AdmissionReleasingStream`
    under a shielded `CancelScope` ensures pre-registration reservations are
    released immediately even when the outer keep-alive generator never started.
    """

    def __init__(
        self,
        content: AsyncGenerator[str, None],
        owner: AdmissionReleasingStream[str],
        media_type: str = "text/event-stream",
    ) -> None:
        self._content = content
        self._owner = owner
        super().__init__(content=content, media_type=media_type)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with CancelScope(shield=True):
                try:
                    await self._content.aclose()
                finally:
                    if self._owner is not self._content:
                        await self._owner.aclose()


def sse_streaming_response(
    generator: AsyncGenerator[str, None],
    keep_alive_interval: float = 0.0,
) -> StreamingResponse:
    """Wrap an SSE generator into a `StreamingResponse`.

    Uses `ClosingStreamingResponse` when the stream carries an admission
    reservation so disconnects before registration release capacity
    deterministically; leaves the default path unwrapped.
    """
    content = with_sse_keep_alive(generator, keep_alive_interval)
    if isinstance(generator, AdmissionReleasingStream):
        return ClosingStreamingResponse(
            content=content,
            owner=generator,
            media_type="text/event-stream",
        )
    return StreamingResponse(content=content, media_type="text/event-stream")
