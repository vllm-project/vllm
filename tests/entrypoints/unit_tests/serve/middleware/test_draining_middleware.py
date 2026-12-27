# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""While the server drains, new work gets 503 but routes that abort requests, or
only read or cancel stored background responses, stay available."""

from argparse import Namespace

import pytest
from fastapi import FastAPI
from prometheus_client import CollectorRegistry
from starlette.testclient import TestClient

from vllm.entrypoints.launchers.api_server.entry import build_app
from vllm.entrypoints.serve.middleware.draining import DrainingMiddleware


@pytest.fixture(scope="module")
def should_do_global_cleanup_after_test() -> bool:
    return False


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.add_middleware(DrainingMiddleware)

    async def ok():
        return {"ok": True}

    app.add_api_route("/v1/responses", ok, methods=["POST"])
    app.add_api_route("/v1/responses/{response_id}", ok, methods=["GET"])
    app.add_api_route("/v1/responses/{response_id}/cancel", ok, methods=["POST"])
    app.add_api_route("/abort_requests", ok, methods=["POST"])
    app.add_api_route("/inference/v1/abort_requests", ok, methods=["POST"])
    app.state.draining = True
    return TestClient(app)


def test_new_work_is_rejected(client):
    response = client.post("/v1/responses", json={})
    assert response.status_code == 503
    assert response.headers["connection"] == "close"


@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/v1/responses/resp_1"), ("POST", "/v1/responses/resp_1/cancel")],
)
def test_stored_responses_stay_available(client, method, path):
    """The store lives in this process, so the drain is the last chance to read
    or cancel a background response."""
    assert client.request(method, path).status_code == 200


@pytest.mark.parametrize("path", ["/abort_requests", "/inference/v1/abort_requests"])
def test_aborts_stay_available(client, path):
    """Aborting in-flight requests lets the drain finish sooner."""
    assert client.post(path, json={"request_ids": ["r"]}).status_code == 200


def test_cohere_rejection_uses_cohere_error_body(monkeypatch):
    pytest.importorskip("cohere")
    import vllm.entrypoints.serve.instrumentator.metrics as metrics_mod

    monkeypatch.setenv("VLLM_ENABLE_COHERE_API", "1")
    registry = CollectorRegistry()
    monkeypatch.setattr(metrics_mod, "get_prometheus_registry", lambda: registry)
    args = Namespace(
        disable_fastapi_docs=True,
        enable_offline_docs=False,
        root_path=None,
        allowed_origins=["*"],
        allow_credentials=False,
        allowed_methods=["*"],
        allowed_headers=["*"],
        api_key=None,
        enable_request_id_headers=False,
        enable_fault_tolerance=False,
        middleware=[],
        log_error_stack=False,
    )
    app = build_app(args, supported_tasks=("generate",))
    app.state.draining = True

    response = TestClient(app).post("/cohere/v2/chat", json={})
    assert response.status_code == 503
    assert response.json() == {"message": "The server is shutting down."}
