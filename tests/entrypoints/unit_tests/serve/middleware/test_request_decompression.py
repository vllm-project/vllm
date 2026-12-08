# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for zstd/Brotli request-body decompression."""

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

    app.add_middleware(
        RequestDecompressionMiddleware, max_body_bytes=max_body_bytes
    )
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


def test_decompressed_body_over_limit_returns_413():
    body = b"x" * 100
    compressed = zstandard.ZstdCompressor().compress(body)

    response = make_client(max_body_bytes=10).post(
        "/echo", content=compressed, headers={"content-encoding": "zstd"}
    )

    assert response.status_code == 413


def test_compressed_body_over_limit_returns_413():
    response = make_client(max_body_bytes=10).post(
        "/echo", content=b"x" * 11, headers={"content-encoding": "zstd"}
    )

    assert response.status_code == 413
