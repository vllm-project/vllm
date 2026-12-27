# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The multi-API-server launcher sends SIGUSR1 to its API server workers before
it drains the engines: each worker then reports draining (so new realtime
sessions are refused) and treats the engines exiting as part of the shutdown,
while it keeps serving connections."""

import asyncio
import os
import signal
import socket

import httpx
import pytest
from fastapi import FastAPI

from vllm.entrypoints.launchers.launcher import serve_http


@pytest.mark.asyncio
async def test_drain_signal_marks_draining_and_keeps_serving():
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"ok": True}

    app.state.engine_client = None
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/health"
    task = asyncio.create_task(
        serve_http(app, sock, host="127.0.0.1", port=port, log_level="warning")
    )
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            for _ in range(100):
                try:
                    if (await client.get(url)).status_code == 200:
                        break
                except httpx.ConnectError:
                    await asyncio.sleep(0.05)
            else:
                pytest.fail("server did not start")

            os.kill(os.getpid(), signal.SIGUSR1)
            for _ in range(100):
                if app.state.draining:
                    break
                await asyncio.sleep(0.01)

            assert app.state.draining
            assert app.state.server.shutdown_requested
            # A new connection is still served.
            async with httpx.AsyncClient(timeout=5) as new_client:
                assert (await new_client.get(url)).status_code == 200
    finally:
        app.state.server.should_exit = True
        shutdown_coro = await asyncio.wait_for(task, timeout=10)
        shutdown_coro.close()


def test_rust_frontend_start_draining_sends_sigusr1(monkeypatch):
    from vllm.v1.utils import RustFrontendProcessManager

    class _Proc:
        pid = 4242

        def is_alive(self):
            return True

    manager = RustFrontendProcessManager.__new__(RustFrontendProcessManager)
    manager.processes = [_Proc()]
    sent = []
    monkeypatch.setattr(
        "vllm.v1.utils.os.kill", lambda pid, sig: sent.append((pid, sig))
    )

    manager.start_draining()

    assert sent == [(4242, signal.SIGUSR1)]
