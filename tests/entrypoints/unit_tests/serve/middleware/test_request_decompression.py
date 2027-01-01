# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for zstd/Brotli request-body decompression."""

import asyncio

import brotli
import pytest
import zstandard
from fastapi import FastAPI, Request
from starlette.testclient import TestClient

from vllm.entrypoints.serve.middleware.decompress import (
    RequestDecompressionMiddleware,
)

pytestmark = [pytest.mark.cpu_test]


def make_client(max_body_bytes: int = 1024) -> TestClient:
    app = FastAPI()

    @app.post("/echo")
    async def echo(request: Request):
        return {"body": (await request.body()).decode()}

    @app.post("/headers")
    async def headers(request: Request):
        return {
            "content-encoding": request.headers.get("content-encoding"),
            "content-length": request.headers.get("content-length"),
        }

    app.add_middleware(RequestDecompressionMiddleware, max_body_bytes=max_body_bytes)
    return TestClient(app)


def test_zstd_body_is_decompressed():
    body = b'{"messages": ["hello"]}'
    compressed = zstandard.ZstdCompressor().compress(body)

    response = make_client().post(
        "/echo", content=compressed, headers={"content-encoding": "zstd"}
    )

    assert response.status_code == 200
    assert response.json() == {"body": body.decode()}


def test_brotli_body_is_decompressed():
    body = b'{"messages": ["hello"]}'
    compressed = brotli.compress(body)

    response = make_client().post(
        "/echo", content=compressed, headers={"content-encoding": "br"}
    )

    assert response.status_code == 200
    assert response.json() == {"body": body.decode()}


def test_body_without_encoding_passes_through():
    body = b'{"messages": ["hello"]}'

    response = make_client().post("/echo", content=body)

    assert response.status_code == 200
    assert response.json() == {"body": body.decode()}


def test_decompression_rewrites_headers():
    body = b"hello"
    compressed = zstandard.ZstdCompressor().compress(body)

    response = make_client().post(
        "/headers", content=compressed, headers={"content-encoding": "zstd"}
    )

    assert response.status_code == 200
    assert response.json() == {
        "content-encoding": None,
        "content-length": str(len(body)),
    }


def test_unsupported_encoding_returns_415():
    response = make_client().post(
        "/echo", content=b"anything", headers={"content-encoding": "gzip"}
    )

    assert response.status_code == 415
    assert "zstd or br" in response.json()["error"]["message"]


@pytest.mark.parametrize(
    ("encoding", "payload"),
    [("zstd", b"not a zstd frame"), ("br", b"not a brotli stream")],
)
def test_malformed_body_returns_400(encoding, payload):
    response = make_client().post(
        "/echo", content=payload, headers={"content-encoding": encoding}
    )

    assert response.status_code == 400
    assert "Invalid" in response.json()["error"]["message"]


@pytest.mark.parametrize("encoding", ["zstd", "br"])
def test_decoded_body_size_limit(encoding):
    body = b"x" * 100
    compressed = (
        zstandard.ZstdCompressor().compress(body)
        if encoding == "zstd"
        else brotli.compress(body)
    )
    assert len(compressed) < len(body) - 1
    headers = {"content-encoding": encoding}

    at_limit = make_client(max_body_bytes=len(body)).post(
        "/echo", content=compressed, headers=headers
    )
    over_limit = make_client(max_body_bytes=len(body) - 1).post(
        "/echo", content=compressed, headers=headers
    )

    assert at_limit.status_code == 200
    assert at_limit.json() == {"body": body.decode()}
    assert over_limit.status_code == 413


def test_compressed_body_over_limit_returns_413():
    response = make_client(max_body_bytes=10).post(
        "/echo", content=b"x" * 11, headers={"content-encoding": "zstd"}
    )

    assert response.status_code == 413


def test_receive_after_body_uses_original_channel():
    """A disconnect listener must poll the original channel after the body.

    `@with_cancellation` routes keep polling `receive()` after reading the
    body (see `listen_for_disconnect`). If the middleware answered that poll
    itself with `http.disconnect`, the listener would cancel the handler while
    the client is still waiting for its response.
    """
    body = b'{"input": "hello"}'
    compressed = zstandard.ZstdCompressor().compress(body)
    calls = 0
    seen = []

    async def receive():
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"type": "http.request", "body": compressed, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    async def app(scope, receive, send):
        seen.append(await receive())
        seen.append(await receive())

    scope = {"type": "http", "headers": [(b"content-encoding", b"zstd")]}
    middleware = RequestDecompressionMiddleware(app, max_body_bytes=1024)
    asyncio.run(middleware(scope, receive, send))

    assert seen[0]["body"] == body
    # The second read reached the original channel instead of being answered
    # by the middleware itself.
    assert calls == 2
