# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Non-object JSON on /scale_elastic_ep is a 400 and does not scale."""

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.serve.elastic_ep.api_router import router
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler

pytestmark = pytest.mark.cpu_test


class Engine:
    def __init__(self):
        self.calls: list[tuple[int, int]] = []

    async def scale_elastic_ep(self, new_data_parallel_size, drain_timeout):
        self.calls.append((new_data_parallel_size, drain_timeout))


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    init_exception_handler(app)
    app.state.engine_client = Engine()
    app.state.args = SimpleNamespace(log_error_stack=False)
    return TestClient(app, raise_server_exceptions=False)


def post(client, body):
    return client.post(
        "/scale_elastic_ep",
        content=json.dumps(body),
        headers={"content-type": "application/json"},
    )


@pytest.mark.parametrize("body", [[], 1, "x", None])
def test_non_object_body_is_rejected(client, body):
    response = post(client, body)
    assert response.status_code == 400, response.text
    assert client.app.state.engine_client.calls == []


def test_object_body_reaches_the_engine(client):
    response = post(client, {"new_data_parallel_size": 2})
    assert response.status_code == 200, response.text
    assert client.app.state.engine_client.calls == [(2, 120)]
