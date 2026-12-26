# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Malformed bodies on RL dev routes are 400s that never reach the engine."""

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.rl.online.api_router import router as rl_router
from vllm.entrypoints.serve.dev.rpc.api_router import router as rpc_router
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler

pytestmark = pytest.mark.cpu_test


class Engine:
    def __init__(self):
        self.calls: list[str] = []

    def __getattr__(self, name):
        async def call(*args, **kwargs):
            self.calls.append(name)

        return call


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(rl_router)
    app.include_router(rpc_router)
    init_exception_handler(app)
    app.state.engine_client = Engine()
    app.state.args = SimpleNamespace(log_error_stack=False)
    return TestClient(app)


def post(client, path, body):
    return client.post(
        path, content=json.dumps(body), headers={"content-type": "application/json"}
    )


@pytest.mark.parametrize(
    "path",
    [
        "/abort_requests",
        "/init_weight_transfer_engine",
        "/update_weights",
        "/weight_checker",
        "/collective_rpc",
    ],
)
@pytest.mark.parametrize("body", [[], 1, "x", None])
def test_non_object_body_is_rejected(client, path, body):
    assert post(client, path, body).status_code == 400
    assert client.app.state.engine_client.calls == []


@pytest.mark.parametrize("path", ["/abort_requests", "/collective_rpc"])
@pytest.mark.parametrize("content_type", ["text/plain", None])
def test_non_json_content_type_is_rejected(client, path, content_type):
    # A browser sends a text/plain POST cross-origin without a CORS preflight.
    body = json.dumps({"request_ids": ["a"], "method": "m"})
    headers = {"content-type": content_type} if content_type else {}
    assert client.post(path, content=body, headers=headers).status_code == 400
    assert client.app.state.engine_client.calls == []


@pytest.mark.parametrize(
    "path,body",
    [
        ("/init_weight_transfer_engine", {}),
        ("/init_weight_transfer_engine", {"init_info": []}),
        ("/init_weight_transfer_engine", {"init_info": 1}),
        ("/update_weights", {}),
        ("/update_weights", {"update_info": 1}),
        ("/update_weights", {"update_info": [1, 2]}),
        ("/update_weights", {"update_info": "x"}),
        ("/finish_weight_update", []),
        ("/finish_weight_update", 1),
        ("/finish_weight_update", "x"),
        ("/finish_weight_update", {"model": None}),
        ("/finish_weight_update", {"model": None, "baseline": {"k": "v"}}),
        ("/finish_weight_update", {"model": "invalid"}),
        ("/finish_weight_update", {"weight_version": 1}),
        ("/weight_checker", {"action": "checksum", "model": None}),
        ("/weight_checker", {"action": "checksum", "model": "invalid"}),
        ("/weight_checker", {"action": "compare", "baseline": {"k": 1}}),
    ],
)
def test_invalid_field_is_rejected_before_the_engine(client, path, body):
    # Reaching the engine would also abort an in-progress weight update.
    response = post(client, path, body)
    assert response.status_code == 400
    if isinstance(body, dict) and "model" in body:
        assert response.json()["error"]["param"] == "body.model"
    assert client.app.state.engine_client.calls == []


@pytest.mark.parametrize(
    "path,body,engine_call",
    [
        ("/abort_requests", {"request_ids": ["a"]}, "abort"),
        (
            "/init_weight_transfer_engine",
            {"init_info": {}},
            "init_weight_transfer_engine",
        ),
        ("/update_weights", {"update_info": {"names": []}}, "update_weights"),
        ("/update_weights", {"update_info": [{}, {}]}, "update_weights"),
        ("/collective_rpc", {"method": "m"}, "collective_rpc"),
        (
            "/shutdown_weight_transfer_engine",
            {},
            "shutdown_weight_transfer_engine",
        ),
        ("/finish_weight_update", {}, "finish_weight_update"),
        (
            "/finish_weight_update",
            {"weight_version": "v1"},
            "finish_weight_update",
        ),
        ("/weight_checker", {"action": "reset"}, "collective_rpc"),
    ],
)
def test_valid_body_reaches_the_engine(client, path, body, engine_call):
    assert post(client, path, body).status_code == 200
    assert client.app.state.engine_client.calls == [engine_call]


def test_finish_weight_update_accepts_omitted_body(client):
    assert client.post("/finish_weight_update").status_code == 200
    assert client.app.state.engine_client.calls == ["finish_weight_update"]
