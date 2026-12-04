# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from fastapi import FastAPI, WebSocket
from starlette.status import WS_1008_POLICY_VIOLATION
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from vllm.entrypoints.common.cli_args import FrontendArgs
from vllm.entrypoints.serve.middleware.register import init_entrypoints_middleware


def _make_client(allowed_origins: list[str] | None = None) -> TestClient:
    args = FrontendArgs()
    if allowed_origins is not None:
        args.allowed_origins = allowed_origins

    app = FastAPI()

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": "private-model"}]}

    @app.post("/v1/chat/completions")
    async def chat():
        return {"message": {"content": "ok"}}

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        await websocket.send_text("connected")

    init_entrypoints_middleware(args, app, ())
    return TestClient(app)


def test_default_origins_prevent_cross_origin_reads_and_json_requests():
    client = _make_client()
    response = client.get("/v1/models", headers={"Origin": "http://attacker.example"})
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers

    preflight = client.options(
        "/v1/chat/completions",
        headers={
            "Origin": "http://attacker.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert preflight.status_code == 400
    assert "access-control-allow-origin" not in preflight.headers


def test_explicit_origin_allows_browser_requests():
    client = _make_client(["http://trusted.example"])
    response = client.get("/v1/models", headers={"Origin": "http://trusted.example"})
    assert response.headers["access-control-allow-origin"] == "http://trusted.example"

    preflight = client.options(
        "/v1/chat/completions",
        headers={
            "Origin": "http://trusted.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "http://trusted.example"


@pytest.mark.parametrize(
    ("url", "headers", "allowed_origins"),
    [
        ("/ws", {}, None),
        ("/ws", {"origin": "http://testserver"}, None),
        (
            "wss://testserver/ws",
            {"host": "testserver:443", "origin": "https://testserver"},
            None,
        ),
        ("/ws", {"host": "[::1]:8000", "origin": "http://[::1]:8000"}, None),
        ("/ws", {"origin": "https://trusted.example"}, ["https://trusted.example"]),
        ("/ws", {"origin": "https://trusted.example"}, ["*"]),
    ],
    ids=["native", "same-origin", "tls-default-port", "ipv6", "allowlist", "wildcard"],
)
def test_websocket_accepts_allowed_origins(url, headers, allowed_origins):
    client = _make_client(allowed_origins)
    with client.websocket_connect(url, headers=headers.copy()) as websocket:
        assert websocket.receive_text() == "connected"


@pytest.mark.parametrize(
    ("headers", "allowed_origins"),
    [
        ({"origin": "https://unlisted.example"}, None),
        ({"origin": "https://unlisted.example"}, ["https://trusted.example"]),
        ({"origin": "https://testserver"}, None),
        ({"origin": "http://testserver:8000"}, None),
        ({"origin": "null"}, None),
        ({"origin": "http://testserver", "Origin": "http://other.example"}, None),
    ],
    ids=["default", "allowlist", "scheme", "port", "opaque", "multiple"],
)
def test_websocket_rejects_disallowed_origins(headers, allowed_origins):
    client = _make_client(allowed_origins)
    with (
        pytest.raises(WebSocketDisconnect) as error,
        client.websocket_connect("/ws", headers=headers.copy()),
    ):
        pytest.fail("Expected the server to reject the WebSocket handshake")

    assert error.value.code == WS_1008_POLICY_VIOLATION
