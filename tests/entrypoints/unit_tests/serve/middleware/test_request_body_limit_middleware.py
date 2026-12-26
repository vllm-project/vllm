# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from argparse import Namespace
from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI, Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.testclient import TestClient

from vllm.entrypoints.common.cli_args import (
    FrontendArgs,
    make_arg_parser,
    validate_parsed_serve_args,
)
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.entrypoints.serve.middleware.register import init_entrypoints_middleware
from vllm.entrypoints.serve.middleware.request_body_limit import (
    RequestBodyLimitMiddleware,
    resolve_http_max_request_body_size,
)
from vllm.utils.argparse_utils import FlexibleArgumentParser


def _make_app(
    max_body_size: int,
    *,
    with_vllm_exception_handlers: bool = False,
    root_path: str = "",
) -> tuple[FastAPI, list[str]]:
    """Build a minimal FastAPI app with RequestBodyLimitMiddleware."""
    app = FastAPI(root_path=root_path)
    called_paths: list[str] = []

    if with_vllm_exception_handlers:
        app.state.args = Namespace(log_error_stack=False)
        init_exception_handler(app)

    app.add_middleware(RequestBodyLimitMiddleware, max_body_size=max_body_size)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.body()
        called_paths.append("/v1/chat/completions")
        return JSONResponse({"received_bytes": len(body)})

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        body = await request.body()
        called_paths.append("/v1/messages")
        return JSONResponse({"received_bytes": len(body)})

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request):
        body = await request.body()
        called_paths.append("/v1/messages/count_tokens")
        return JSONResponse({"received_bytes": len(body)})

    @app.post("/v1/swallow")
    async def swallow_errors(request: Request):
        try:
            body = await request.body()
        except Exception:
            return JSONResponse({"error": "swallowed"}, status_code=500)
        called_paths.append("/v1/swallow")
        return JSONResponse({"received_bytes": len(body)})

    @app.post("/v1/stream")
    async def stream_sse(request: Request):
        body = await request.body()
        called_paths.append("/v1/stream")

        async def _events() -> AsyncIterator[bytes]:
            yield f"data: {len(body)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(_events(), media_type="text/event-stream")

    return app, called_paths


async def _run_raw_asgi(
    app,
    *,
    path: str,
    headers: list[tuple[bytes, bytes]],
    chunks: list[bytes],
    root_path: str = "",
) -> tuple[int, dict[str, str], bytes, int]:
    """Drive an ASGI app directly to exercise chunked/lying Content-Length paths."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": root_path + path,
        "raw_path": (root_path + path).encode("ascii"),
        "root_path": root_path,
        "query_string": b"",
        "headers": headers,
    }
    chunk_iter = iter(chunks)
    receive_calls = 0

    async def receive():
        nonlocal receive_calls
        receive_calls += 1
        try:
            chunk = next(chunk_iter)
            return {"type": "http.request", "body": chunk, "more_body": True}
        except StopIteration:
            return {"type": "http.request", "body": b"", "more_body": False}

    status_code = 0
    resp_headers: dict[str, str] = {}
    resp_body = bytearray()

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
            resp_headers.update(
                {
                    k.decode("latin-1").lower(): v.decode("latin-1")
                    for k, v in message.get("headers", [])
                }
            )
        elif message["type"] == "http.response.body":
            resp_body.extend(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, resp_headers, bytes(resp_body), receive_calls


def test_exact_boundary_accepts_limit_and_rejects_limit_plus_one():
    app, called = _make_app(max_body_size=16)
    client = TestClient(app)

    ok_resp = client.post("/v1/chat/completions", content=b"a" * 16)
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {"received_bytes": 16}
    assert called == ["/v1/chat/completions"]

    too_big = client.post("/v1/chat/completions", content=b"a" * 17)
    assert too_big.status_code == 413
    body = too_big.json()
    assert body["error"]["code"] == 413
    assert "16 bytes" in body["error"]["message"]
    # Fast-path Content-Length rejection must not invoke the route handler.
    assert called == ["/v1/chat/completions"]


@pytest.mark.asyncio
async def test_fast_path_content_length_skips_body_read():
    app, called = _make_app(max_body_size=10)
    status, _, raw_body, receive_calls = await _run_raw_asgi(
        app,
        path="/v1/chat/completions",
        headers=[(b"content-length", b"999")],
        chunks=[b"x" * 999],
    )
    assert status == 413
    assert receive_calls == 0
    assert called == []
    assert b"10 bytes" in raw_body


@pytest.mark.asyncio
@pytest.mark.parametrize("with_handlers", [False, True])
async def test_chunked_stream_aborts_incrementally_with_413(with_handlers: bool):
    app, called = _make_app(
        max_body_size=10,
        with_vllm_exception_handlers=with_handlers,
    )
    status, _, raw_body, receive_calls = await _run_raw_asgi(
        app,
        path="/v1/chat/completions",
        headers=[(b"transfer-encoding", b"chunked")],
        chunks=[b"12345", b"67890", b"X", b"never-read"],
    )
    assert status == 413
    assert called == []
    # Stopped as soon as cumulative bytes reached 11 (chunk 3); chunk 4 not read.
    assert receive_calls == 3
    assert b'"code":413' in raw_body or b'"code": 413' in raw_body


@pytest.mark.asyncio
async def test_understated_and_malformed_content_length_caught_on_stream():
    app, called = _make_app(max_body_size=10, with_vllm_exception_handlers=True)

    # Understated Content-Length header
    status, _, _, _ = await _run_raw_asgi(
        app,
        path="/v1/chat/completions",
        headers=[(b"content-length", b"5")],
        chunks=[b"a" * 6, b"b" * 6],
    )
    assert status == 413
    assert called == []

    # Malformed non-numeric Content-Length header does not crash
    status, _, _, _ = await _run_raw_asgi(
        app,
        path="/v1/chat/completions",
        headers=[(b"content-length", b"not-a-number")],
        chunks=[b"a" * 11],
    )
    assert status == 413
    assert called == []


@pytest.mark.asyncio
async def test_route_catching_exception_still_returns_413():
    app, called = _make_app(max_body_size=8, with_vllm_exception_handlers=True)
    status, _, _, _ = await _run_raw_asgi(
        app,
        path="/v1/swallow",
        headers=[(b"transfer-encoding", b"chunked")],
        chunks=[b"12345", b"67890"],
    )
    assert status == 413
    assert called == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "root_path"),
    [
        ("/v1/messages", ""),
        ("/v1/messages/count_tokens", ""),
        ("/v1/messages", "/proxy"),
    ],
)
async def test_anthropic_error_envelope_on_fast_and_chunked_paths(
    path: str, root_path: str
):
    app, _ = _make_app(
        max_body_size=10,
        with_vllm_exception_handlers=True,
        root_path=root_path,
    )

    # Fast path (Content-Length)
    status, _, raw_body, _ = await _run_raw_asgi(
        app,
        path=path,
        root_path=root_path,
        headers=[(b"content-length", b"20")],
        chunks=[b"x" * 20],
    )
    assert status == 413
    payload = json.loads(raw_body)
    assert payload["type"] == "error"
    assert payload["error"]["type"] == "request_too_large"
    assert "10 bytes" in payload["error"]["message"]

    # Chunked streaming path
    status, _, raw_body, _ = await _run_raw_asgi(
        app,
        path=path,
        root_path=root_path,
        headers=[(b"transfer-encoding", b"chunked")],
        chunks=[b"123456", b"789012"],
    )
    assert status == 413
    payload = json.loads(raw_body)
    assert payload["type"] == "error"
    assert payload["error"]["type"] == "request_too_large"


def test_sse_streaming_response_passes_through_unbuffered():
    app, called = _make_app(max_body_size=64)
    client = TestClient(app)

    with client.stream("POST", "/v1/stream", content=b"hello") as resp:
        assert resp.status_code == 200
        lines = [line for line in resp.iter_lines() if line]
    assert lines == ["data: 5", "data: [DONE]"]
    assert called == ["/v1/stream"]


@pytest.mark.asyncio
async def test_non_http_scopes_pass_through():
    seen_types: list[str] = []

    async def inner(scope, receive, send):
        seen_types.append(scope["type"])

    mw = RequestBodyLimitMiddleware(inner, max_body_size=16)

    async def noop_receive():
        return {}

    async def noop_send(_msg):
        return None

    await mw({"type": "lifespan"}, noop_receive, noop_send)
    await mw({"type": "websocket"}, noop_receive, noop_send)
    assert seen_types == ["lifespan", "websocket"]


def test_middleware_constructor_rejects_non_positive_limit():
    async def inner(scope, receive, send):
        return None

    with pytest.raises(ValueError, match="positive"):
        RequestBodyLimitMiddleware(inner, max_body_size=0)
    with pytest.raises(ValueError, match="positive"):
        RequestBodyLimitMiddleware(inner, max_body_size=-1)


def test_resolve_http_max_request_body_size_precedence(monkeypatch):
    monkeypatch.delenv("VLLM_HTTP_MAX_REQUEST_BODY_SIZE", raising=False)
    assert resolve_http_max_request_body_size(None) is None
    assert resolve_http_max_request_body_size(0) is None
    assert resolve_http_max_request_body_size(1024) == 1024

    monkeypatch.setenv("VLLM_HTTP_MAX_REQUEST_BODY_SIZE", "2048")
    assert resolve_http_max_request_body_size(None) == 2048
    # CLI takes precedence over env, including explicit 0 to disable.
    assert resolve_http_max_request_body_size(512) == 512
    assert resolve_http_max_request_body_size(0) is None

    monkeypatch.setenv("VLLM_HTTP_MAX_REQUEST_BODY_SIZE", "0")
    assert resolve_http_max_request_body_size(None) is None

    monkeypatch.setenv("VLLM_HTTP_MAX_REQUEST_BODY_SIZE", "-5")
    with pytest.raises(ValueError, match="VLLM_HTTP_MAX_REQUEST_BODY_SIZE"):
        resolve_http_max_request_body_size(None)

    with pytest.raises(ValueError, match="--http-max-request-body-size"):
        resolve_http_max_request_body_size(-1)


def test_init_entrypoints_middleware_ordering_and_headers(monkeypatch):
    monkeypatch.delenv("VLLM_HTTP_MAX_REQUEST_BODY_SIZE", raising=False)
    args = FrontendArgs(
        api_key=["secret"],
        enable_request_id_headers=True,
        allowed_origins=["http://trusted.example"],
        http_max_request_body_size=16,
    )
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.body()
        return {"len": len(body)}

    init_entrypoints_middleware(args, app, ())
    client = TestClient(app)

    # Unauthenticated oversized request gets 401 before body limit runs.
    unauth = client.post("/v1/chat/completions", content=b"x" * 100)
    assert unauth.status_code == 401

    # Authenticated oversized request gets 413 with X-Request-Id and CORS headers.
    resp = client.post(
        "/v1/chat/completions",
        content=b"x" * 100,
        headers={
            "Authorization": "Bearer secret",
            "Origin": "http://trusted.example",
            "X-Request-Id": "req-413-test",
        },
    )
    assert resp.status_code == 413
    assert resp.headers.get("x-request-id") == "req-413-test"
    assert resp.headers.get("access-control-allow-origin") == "http://trusted.example"


def test_cli_arg_parsing_and_validation():
    parser = make_arg_parser(FlexibleArgumentParser())
    parsed_default = parser.parse_args([])
    assert parsed_default.http_max_request_body_size is None

    parsed_limit = parser.parse_args(["--http-max-request-body-size", "1048576"])
    assert parsed_limit.http_max_request_body_size == 1048576

    parsed_zero = parser.parse_args(["--http-max-request-body-size", "0"])
    assert parsed_zero.http_max_request_body_size == 0

    parsed_neg = parser.parse_args(["--http-max-request-body-size", "-1"])
    parsed_neg.subparser = "serve"
    with pytest.raises(ValueError, match="--http-max-request-body-size"):
        validate_parsed_serve_args(parsed_neg)
