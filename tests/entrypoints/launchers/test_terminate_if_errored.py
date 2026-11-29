# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the API server's engine-death shutdown decision."""

import uvicorn

from vllm.entrypoints.launchers.launcher import terminate_if_errored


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
