# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
import logging
from contextlib import aclosing

import pytest
from fastapi import FastAPI
from starlette.responses import JSONResponse, StreamingResponse
from starlette.testclient import TestClient
from starlette.types import Message, Receive, Send

from vllm.entrypoints.serve.middleware.log_response import (
    _log_streaming_response,
    log_response,
)


@pytest.fixture
def app():
    app = FastAPI()
    app.middleware("http")(log_response)
    return app


async def _receive() -> Message:
    return await asyncio.Future()


async def _request(app: FastAPI, send: Send, receive: Receive = _receive) -> None:
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "query_string": b"",
        "headers": [],
        "asgi": {"version": "3.0", "spec_version": "2.3"},
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=3)


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True], ids=["complete", "disconnect"])
async def test_response_logging_forwards_sse_before_stream_ends(app, disconnect):
    first = b": first\n\n"
    done = b"data: [DONE]\n\n"
    trailer = b": trailing comment\n\n"
    first_sent = asyncio.Event()
    ready_for_disconnect = asyncio.Event()
    finalized = asyncio.Event()
    messages = []

    @app.get("/")
    async def endpoint():
        async def stream():
            try:
                yield first
                if disconnect:
                    ready_for_disconnect.set()
                    await asyncio.Future()
                await first_sent.wait()
                yield done
                yield trailer
            finally:
                finalized.set()

        return StreamingResponse(stream(), media_type="text/event-stream")

    async def receive() -> Message:
        if disconnect:
            await first_sent.wait()
            await ready_for_disconnect.wait()
            return {"type": "http.disconnect"}
        return await _receive()

    async def send(message: Message) -> None:
        messages.append(message)
        if message.get("body") == first:
            first_sent.set()

    await _request(app, send, receive)

    body = [message["body"] for message in messages if message.get("body")]
    assert body == ([first] if disconnect else [first, done, trailer])
    assert finalized.is_set()
    if not disconnect:
        assert messages[-1] == {
            "type": "http.response.body",
            "body": b"",
            "more_body": False,
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra, content_type",
    [("", "text/event-stream; charset=utf-8"), ("!", "Text/Event-Stream")],
    ids=["exact-limit", "truncated"],
)
async def test_sse_log_preview_ignores_invalid_payloads_and_preserves_bytes(
    app, caplog, extra, content_type
):
    caplog.set_level(logging.INFO, logger=log_response.__module__)
    text = "x" * 2047 + "中" + extra
    frame = (
        b"data:"
        + json.dumps(
            {
                "object": "chat.completion.chunk",
                "choices": [{"delta": {"content": text}}],
            },
            ensure_ascii=False,
        ).encode()
        + b"\r\n\r\n"
    )
    split = frame.index("中".encode()) + 1
    chunks = [
        b"data: null\n\n",
        b'data: {"object":"chat.completion.chunk","choices":[{"delta":null}]}\n\n',
        b'data: {"object":"text_completion","choices":[{"text":42}]}\n\n',
        b'data: {"object":"text_completion","choices":{"0":{}}}\n\n',
        memoryview(frame[:split]),
        frame[split:],
        b"data: [DO",
        b"NE]\n\n",
        b": after done\n\n",
    ]

    @app.get("/")
    async def endpoint():
        return StreamingResponse(iter(chunks), headers={"content-type": content_type})

    messages = []

    async def send(message: Message) -> None:
        messages.append(message)

    await _request(app, send)

    assert b"".join(m.get("body", b"") for m in messages) == b"".join(chunks)
    assert messages[-1]["more_body"] is False
    preview = text[:2048] + ("...[truncated]" if extra else "")
    assert repr(preview) in caplog.text


@pytest.mark.asyncio
async def test_sse_logging_abandons_oversized_line_without_interrupting_stream(
    app, caplog
):
    caplog.set_level(logging.DEBUG, logger=log_response.__module__)
    chunks = [b"data: ", b"x" * 32768, b"x" * 32768, b"\n\ndata: [DONE]\n\n"]

    @app.get("/")
    async def endpoint():
        return StreamingResponse(iter(chunks), media_type="text/event-stream")

    messages = []

    async def send(message: Message) -> None:
        messages.append(message)

    await _request(app, send)

    assert b"".join(m.get("body", b"") for m in messages) == b"".join(chunks)
    assert messages[-1]["more_body"] is False
    assert "SSE line exceeds the logging limit" in caplog.text
    assert "streaming_complete" not in caplog.text


@pytest.mark.asyncio
async def test_closing_sse_log_iterator_closes_its_input():
    finalized = asyncio.Event()

    async def stream():
        try:
            yield b": first\n\n"
            await asyncio.Future()
        finally:
            finalized.set()

    body = stream()
    try:
        async with aclosing(_log_streaming_response(body)) as wrapped:
            assert await anext(wrapped) == b": first\n\n"
        assert finalized.is_set()
    finally:
        await body.aclose()


def test_response_logging_preserves_json_response(app, caplog):
    caplog.set_level(logging.INFO, logger=log_response.__module__)

    @app.get("/")
    async def endpoint():
        return JSONResponse({"ok": True})

    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert response.headers["content-type"] == "application/json"
    assert 'response_body={{"ok":true}}' in caplog.text
