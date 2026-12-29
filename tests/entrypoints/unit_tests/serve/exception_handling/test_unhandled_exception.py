# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from argparse import Namespace

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.exceptions import VLLMServerError


@pytest.fixture(scope="module")
def should_do_global_cleanup_after_test() -> bool:
    return False


@pytest.mark.parametrize(
    "exc,connection",
    [(RuntimeError("unhandled"), "close"), (VLLMServerError("handled"), None)],
)
def test_only_unhandled_exception_announces_connection_close(exc, connection):
    """The server closes the connection after an unhandled exception. Without
    `Connection: close`, a pooled client can lose its next request."""
    app = FastAPI()
    app.state.args = Namespace(log_error_stack=False)
    init_exception_handler(app)

    @app.get("/")
    async def fail():
        raise exc

    response = TestClient(app, raise_server_exceptions=False).get("/")
    assert response.status_code == 500
    assert response.headers.get("connection") == connection
