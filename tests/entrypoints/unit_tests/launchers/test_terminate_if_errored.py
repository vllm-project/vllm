# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the API server's engine-death shutdown decision."""

import asyncio
import socket

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

from vllm.entrypoints.launchers.launcher import serve_http, terminate_if_errored
from vllm.entrypoints.serve.instrumentator.health import router
from vllm.v1.engine.exceptions import EngineDeadError


class _EngineStates:
    """The engine states terminate_if_errored reads."""

    def __init__(self, *, errored: bool, running: bool):
        self.errored = errored
        self.is_running = running
        self.should_keep_api_server_alive = False

    async def check_health(self) -> None:
        if self.errored:
            raise EngineDeadError()


def _make_server() -> uvicorn.Server:
    return uvicorn.Server(uvicorn.Config(app=None))


def test_errored_engine_exits_the_server():
    server = _make_server()

    terminate_if_errored(
        server,
        _EngineStates(errored=True, running=False),
        keep_alive_on_engine_death=False,
    )

    assert server.should_exit


def test_keep_alive_on_engine_death_prevents_exit():
    server = _make_server()

    terminate_if_errored(
        server,
        _EngineStates(errored=True, running=False),
        keep_alive_on_engine_death=True,
    )

    assert not server.should_exit


def test_healthy_engine_never_exits():
    server = _make_server()

    terminate_if_errored(
        server,
        _EngineStates(errored=False, running=True),
        keep_alive_on_engine_death=False,
    )

    assert not server.should_exit


def test_engine_requests_keep_alive_prevents_exit():
    server = _make_server()
    engine = _EngineStates(errored=True, running=False)
    engine.should_keep_api_server_alive = True

    terminate_if_errored(server, engine, keep_alive_on_engine_death=False)

    assert not server.should_exit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("keep_alive", "env", "expected_exit"),
    [(None, None, True), (None, "1", False), (True, None, False), (False, "1", True)],
)
async def test_serve_http_tolerates_app_without_init_app_state(
    monkeypatch, keep_alive, env, expected_exit
):
    """A custom app's /health must report engine death and honor keep-alive."""
    if env is None:
        monkeypatch.delenv("VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", raising=False)
    else:
        monkeypatch.setenv("VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", env)
    app = FastAPI()
    app.include_router(router)
    if keep_alive is not None:
        app.state.keep_alive_on_engine_death = keep_alive
    app.state.engine_client = _EngineStates(errored=True, running=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    serve_task = asyncio.create_task(
        serve_http(app, sock, host="127.0.0.1", port=port, log_level="warning")
    )
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.get(f"http://127.0.0.1:{port}/health")
        assert response.status_code == 503
        assert app.state.server.should_exit is expected_exit
    finally:
        app.state.server.should_exit = True
        shutdown = await asyncio.wait_for(serve_task, timeout=10)
        shutdown.close()
