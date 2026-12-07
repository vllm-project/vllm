# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for APIServer exit code behavior when the engine dies vs graceful stop."""

import asyncio
import signal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from vllm.entrypoints.launchers import launcher


def _make_fake_engine(
    *,
    errored: bool = False,
    is_running: bool = True,
    should_keep_alive: bool = False,
) -> SimpleNamespace:
    engine = SimpleNamespace(
        errored=errored,
        is_running=is_running,
        should_keep_api_server_alive=should_keep_alive,
        vllm_config=SimpleNamespace(shutdown_timeout=0),
    )

    def _shutdown(timeout=None):
        # Mirror AsyncLLM.shutdown(): stopping output_handler flips is_running/errored.
        engine.is_running = False
        engine.errored = True

    engine.shutdown = _shutdown
    return engine


def test_terminate_if_errored_marks_server_engine_errored(monkeypatch):
    monkeypatch.setattr(launcher.envs, "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", False)
    server = SimpleNamespace(should_exit=False, engine_errored=False)
    engine = _make_fake_engine(errored=True, is_running=False)

    launcher.terminate_if_errored(server, engine)

    assert server.should_exit is True
    assert server.engine_errored is True


def test_terminate_if_errored_respects_keep_alive(monkeypatch):
    monkeypatch.setattr(launcher.envs, "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", True)
    server = SimpleNamespace(should_exit=False, engine_errored=False)
    engine = _make_fake_engine(errored=True, is_running=False)

    launcher.terminate_if_errored(server, engine)

    assert server.should_exit is False
    assert server.engine_errored is False

    monkeypatch.setattr(launcher.envs, "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", False)
    engine.should_keep_api_server_alive = True
    launcher.terminate_if_errored(server, engine)

    assert server.should_exit is False
    assert server.engine_errored is False


def test_serve_http_exits_nonzero_on_engine_death(monkeypatch):
    async def _run():
        monkeypatch.setattr(launcher.envs, "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", False)
        config = SimpleNamespace(load=MagicMock())
        engine = _make_fake_engine(errored=True, is_running=False)

        async def _fake_serve(sockets=None):
            launcher.terminate_if_errored(server, engine)

        server = SimpleNamespace(
            should_exit=False,
            engine_errored=False,
            serve=_fake_serve,
            shutdown=AsyncMock(),
        )
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "add_signal_handler", MagicMock())
        monkeypatch.setattr(
            launcher.uvicorn, "Config", lambda *_args, **_kwargs: config
        )
        monkeypatch.setattr(
            launcher, "NoSignalServer", lambda _config, **_kwargs: server
        )
        monkeypatch.setattr(launcher, "watchdog_loop", AsyncMock())
        app = SimpleNamespace(routes=[], state=SimpleNamespace(engine_client=engine))

        shutdown_coro = await launcher.serve_http(app, sock=None, port=8000)
        with pytest.raises(SystemExit) as exc_info:
            await shutdown_coro
        assert exc_info.value.code == 1

    asyncio.run(_run())


def test_serve_http_exits_zero_on_graceful_sigterm(monkeypatch):
    async def _run():
        monkeypatch.setattr(launcher.envs, "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", False)
        config = SimpleNamespace(load=MagicMock())
        engine = _make_fake_engine(errored=False, is_running=True)
        registered_handlers = {}

        def _capture_signal_handler(sig, handler):
            registered_handlers[sig] = handler

        async def _fake_serve(sockets=None):
            # Trigger SIGTERM while serving; handle_shutdown cancels this task.
            registered_handlers[signal.SIGTERM]()
            await asyncio.sleep(10)

        server = SimpleNamespace(
            should_exit=False,
            engine_errored=False,
            serve=_fake_serve,
            shutdown=AsyncMock(),
        )
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "add_signal_handler", _capture_signal_handler)
        monkeypatch.setattr(
            launcher.uvicorn, "Config", lambda *_args, **_kwargs: config
        )
        monkeypatch.setattr(
            launcher, "NoSignalServer", lambda _config, **_kwargs: server
        )
        monkeypatch.setattr(launcher, "watchdog_loop", AsyncMock())
        app = SimpleNamespace(routes=[], state=SimpleNamespace(engine_client=engine))

        shutdown_coro = await launcher.serve_http(app, sock=None, port=8000)
        # Graceful SIGTERM must NOT raise SystemExit(1) even though engine.shutdown()
        # sets engine.errored=True and engine.is_running=False.
        await shutdown_coro
        server.shutdown.assert_awaited_once()

    asyncio.run(_run())


def test_serve_http_exits_zero_when_watchdog_ticks_during_sigterm(monkeypatch):
    async def _run():
        monkeypatch.setattr(launcher.envs, "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", False)
        config = SimpleNamespace(load=MagicMock())
        engine = _make_fake_engine(errored=False, is_running=True)
        registered_handlers = {}

        def _capture_signal_handler(sig, handler):
            registered_handlers[sig] = handler

        async def _fake_serve(sockets=None):
            # Simulate SIGTERM arriving, engine.shutdown() flipping errored/is_running,
            # and a watchdog tick calling terminate_if_errored before server_task
            # is cancelled, so serve_http returns normally into the engine_died check.
            registered_handlers[signal.SIGTERM]()
            engine.shutdown()
            launcher.terminate_if_errored(server, engine)

        server = SimpleNamespace(
            should_exit=False,
            engine_errored=False,
            serve=_fake_serve,
            shutdown=AsyncMock(),
        )
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "add_signal_handler", _capture_signal_handler)
        monkeypatch.setattr(
            launcher.uvicorn, "Config", lambda *_args, **_kwargs: config
        )
        monkeypatch.setattr(
            launcher, "NoSignalServer", lambda _config, **_kwargs: server
        )
        monkeypatch.setattr(launcher, "watchdog_loop", AsyncMock())
        app = SimpleNamespace(routes=[], state=SimpleNamespace(engine_client=engine))

        shutdown_coro = await launcher.serve_http(app, sock=None, port=8000)
        assert server.engine_errored is True
        await shutdown_coro

    asyncio.run(_run())


def test_serve_http_exits_zero_when_healthy_server_stops(monkeypatch):
    async def _run():
        monkeypatch.setattr(launcher.envs, "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", False)
        config = SimpleNamespace(load=MagicMock())
        engine = _make_fake_engine(errored=False, is_running=True)

        server = SimpleNamespace(
            should_exit=False,
            engine_errored=False,
            serve=AsyncMock(),
            shutdown=AsyncMock(),
        )
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "add_signal_handler", MagicMock())
        monkeypatch.setattr(
            launcher.uvicorn, "Config", lambda *_args, **_kwargs: config
        )
        monkeypatch.setattr(
            launcher, "NoSignalServer", lambda _config, **_kwargs: server
        )
        monkeypatch.setattr(launcher, "watchdog_loop", AsyncMock())
        app = SimpleNamespace(routes=[], state=SimpleNamespace(engine_client=engine))

        shutdown_coro = await launcher.serve_http(app, sock=None, port=8000)
        await shutdown_coro

    asyncio.run(_run())
