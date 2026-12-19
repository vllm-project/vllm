# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for `vllm/entrypoints/serve/kv_connector/api_router.py`.

Exercises the HTTP status-code mapping of `POST /v1/kv_connector/rpc` (RFC
#51639) against a fake `EngineClient`:

* 200 with the response bytes when the connector returns `bytes` (including
  empty `b""`);
* 404 when no KV connector is configured;
* 501 when the connector returns `None` (not implemented);
* 500 when the connector handler raises;
* `?dp_rank=N` forwarding and 400 when target resolution fails;
* `?connector=` validation in the API process (400 before dispatch).
"""

from argparse import Namespace
from http import HTTPStatus
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient

from vllm.entrypoints.serve.exception_handling.handlers.exception import (
    exception_handler,
)
from vllm.entrypoints.serve.exception_handling.handlers.http import (
    http_exception_handler,
)
from vllm.entrypoints.serve.exception_handling.handlers.validation import (
    validation_exception_handler,
)
from vllm.entrypoints.serve.kv_connector import api_router
from vllm.entrypoints.serve.kv_connector.api_router import attach_router

URL = "/v1/kv_connector/rpc"


class _FakeEngineClient:
    """Stand-in for `EngineClient` used by the router.

    `result` is either the bytes/None to return, or an `Exception` to
    raise. `has_connector` controls whether a KV connector is "configured"
    (drives the 404 branch).
    """

    def __init__(self, result, has_connector: bool = True, kv_transfer_config=None):
        self.result = result
        self.calls = []
        if kv_transfer_config is None and has_connector:
            kv_transfer_config = SimpleNamespace(
                kv_connector="FakeConnector", kv_connector_extra_config={}
            )
        self.vllm_config = SimpleNamespace(kv_transfer_config=kv_transfer_config)

    async def kv_connector_rpc(self, payload: bytes, dp_rank=None, connector=None):
        self.calls.append((payload, dp_rank, connector))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _build_app(client: _FakeEngineClient | None) -> FastAPI:
    app = FastAPI()
    attach_router(app)
    app.state.engine_client = client
    app.state.args = Namespace(log_error_stack=False)
    app.exception_handler(HTTPException)(http_exception_handler)
    # Production maps RequestValidationError to 400, not FastAPI's default 422.
    app.exception_handler(RequestValidationError)(validation_exception_handler)
    app.exception_handler(Exception)(exception_handler)
    return app


def _post(client: _FakeEngineClient | None, body: bytes = b"payload", params=None):
    with TestClient(_build_app(client), raise_server_exceptions=False) as tc:
        return tc.post(URL, content=body, params=params)


def test_returns_bytes_as_200():
    resp = _post(_FakeEngineClient(b"echo:payload"))
    assert resp.status_code == HTTPStatus.OK.value
    assert resp.content == b"echo:payload"
    assert resp.headers["content-type"] == "application/octet-stream"


def test_empty_bytes_is_200_ack():
    resp = _post(_FakeEngineClient(b""))
    assert resp.status_code == HTTPStatus.OK.value
    assert resp.content == b""


def test_none_is_501_not_implemented():
    resp = _post(_FakeEngineClient(None))
    assert resp.status_code == HTTPStatus.NOT_IMPLEMENTED.value


def test_no_connector_is_404():
    resp = _post(_FakeEngineClient(b"unused", has_connector=False))
    assert resp.status_code == HTTPStatus.NOT_FOUND.value


def test_no_engine_client_is_404():
    # The CPU-only render server attaches this route with no engine client.
    resp = _post(None)
    assert resp.status_code == HTTPStatus.NOT_FOUND.value


def test_missing_engine_client_is_404():
    # An app that never initialized engine state must not 500 either.
    app = FastAPI()
    attach_router(app)
    app.state.args = Namespace(log_error_stack=False)
    app.exception_handler(HTTPException)(http_exception_handler)
    app.exception_handler(Exception)(exception_handler)
    with TestClient(app, raise_server_exceptions=False) as tc:
        resp = tc.post(URL, content=b"payload")
    assert resp.status_code == HTTPStatus.NOT_FOUND.value


def test_body_above_max_size_is_413(monkeypatch):
    monkeypatch.setattr(api_router.envs, "VLLM_HTTP_MAX_REQUEST_BODY_SIZE", 4)
    client = _FakeEngineClient(b"ok")
    resp = _post(client, body=b"12345")
    assert resp.status_code == HTTPStatus.REQUEST_ENTITY_TOO_LARGE.value
    assert client.calls == []


def test_handler_exception_is_500():
    resp = _post(_FakeEngineClient(RuntimeError("boom")))
    assert resp.status_code == HTTPStatus.INTERNAL_SERVER_ERROR.value


def test_payload_forwarded_verbatim():
    captured = {}

    class _Capturing(_FakeEngineClient):
        async def kv_connector_rpc(self, payload: bytes, dp_rank=None, connector=None):
            captured["payload"] = payload
            return b"ok"

    resp = _post(_Capturing(b"ok"), body=b"\x00\x01\x02raw")
    assert resp.status_code == HTTPStatus.OK.value
    assert captured["payload"] == b"\x00\x01\x02raw"


def _capture_dp_rank():
    captured = {}

    class _Capturing(_FakeEngineClient):
        async def kv_connector_rpc(self, payload: bytes, dp_rank=None, connector=None):
            captured["dp_rank"] = dp_rank
            return b"ok"

    return _Capturing(b"ok"), captured


def test_dp_rank_defaults_to_none():
    client, captured = _capture_dp_rank()
    assert _post(client).status_code == HTTPStatus.OK.value
    assert captured["dp_rank"] is None


def test_dp_rank_query_param_forwarded():
    client, captured = _capture_dp_rank()
    assert _post(client, params={"dp_rank": 3}).status_code == HTTPStatus.OK.value
    assert captured["dp_rank"] == 3


def test_negative_dp_rank_is_400():
    client, _ = _capture_dp_rank()
    resp = _post(client, params={"dp_rank": -1})
    assert resp.status_code == HTTPStatus.BAD_REQUEST.value


def test_target_resolution_error_is_400():
    resp = _post(_FakeEngineClient(ValueError("dp_rank is required")))
    assert resp.status_code == HTTPStatus.BAD_REQUEST.value
    assert "dp_rank is required" in resp.text


def _multi_client():
    ktc = SimpleNamespace(
        kv_connector="MultiConnector",
        kv_connector_extra_config={
            "connectors": [{"kv_connector": "A"}, {"kv_connector": "B"}]
        },
    )
    return _FakeEngineClient(b"ok", kv_transfer_config=ktc)


@pytest.mark.parametrize("connector", ["B", "*"])
def test_multi_connector_target_forwarded(connector):
    client = _multi_client()
    resp = _post(client, params={"connector": connector})
    assert resp.status_code == HTTPStatus.OK.value
    assert client.calls == [(b"payload", None, connector)]


@pytest.mark.parametrize(
    "params, match",
    [({}, "is required"), ({"connector": "C"}, "is unknown")],
)
def test_bad_multi_connector_target_is_400_without_dispatch(params, match):
    client = _multi_client()
    resp = _post(client, params=params)
    assert resp.status_code == HTTPStatus.BAD_REQUEST.value
    assert match in resp.text
    assert client.calls == []


def test_connector_param_without_multi_connector_is_400():
    client = _FakeEngineClient(b"ok")
    resp = _post(client, params={"connector": "FakeConnector"})
    assert resp.status_code == HTTPStatus.BAD_REQUEST.value
    assert client.calls == []
