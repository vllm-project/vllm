# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the API server's engine-death shutdown decision."""

import asyncio
import contextlib
import socket

import pytest
import uvicorn
from fastapi import FastAPI

from vllm.entrypoints.launchers.launcher import serve_http, terminate_if_errored


class _EngineStates:
    """The engine states terminate_if_errored reads."""

    def __init__(self, *, errored: bool, running: bool):
        self.errored = errored
        self.is_running = running
        self.should_keep_api_server_alive = False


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
async def test_serve_http_tolerates_app_without_init_app_state(monkeypatch):
    """Regression: an app that sets engine_client without running
    init_app_state must not crash serve_http on the keep-alive state
    read; the deprecated env stays its only control."""
    monkeypatch.setenv("VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", "1")
    app = FastAPI()
    app.state.engine_client = _EngineStates(errored=False, running=True)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    serve_task = asyncio.create_task(
        serve_http(
            app,
            sock,
            host="127.0.0.1",
            port=sock.getsockname()[1],
            log_level="warning",
        )
    )
    try:
        await asyncio.sleep(0.5)
        assert not serve_task.done()
        assert app.state.keep_alive_on_engine_death is True
    finally:
        serve_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await serve_task
