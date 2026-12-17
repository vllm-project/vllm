# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Retrying the start and finish of a weight update."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.rl.online.api_router import router
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.core_client import DPLBAsyncMPClient


def test_start_routes_pass_the_version_to_the_engine():
    calls: list[tuple[str, str | None]] = []

    class Engine:
        async def start_weight_update(self, weight_version=None):
            calls.append(("start", weight_version))

        async def start_draft_weight_update(self, weight_version=None):
            calls.append(("start_draft", weight_version))

    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = Engine()
    http = TestClient(app)

    for path, body in [
        ("/start_weight_update", None),
        ("/start_weight_update", {"weight_version": "step-1"}),
        ("/start_draft_weight_update", {"weight_version": "step-1"}),
    ]:
        assert http.post(path, json=body).status_code == 200
    assert calls == [
        ("start", None),
        ("start", "step-1"),
        ("start_draft", "step-1"),
    ]


def test_engine_core_commits_the_version_only_when_asked(monkeypatch):
    engine = object.__new__(EngineCore)
    engine._weight_version = "default"
    engine._finished_weight_version = None
    engine._uncommitted_weight_version = None
    worker_calls: list[str] = []

    def collective_rpc(method: str) -> list[bool]:
        worker_calls.append(method)
        return [False]

    monkeypatch.setattr(engine, "collective_rpc", collective_rpc)

    engine.finish_weight_update("step-1")
    assert engine.get_weight_version() == "default"
    engine.commit_weight_version("step-1")
    assert engine.get_weight_version() == "step-1"

    # a retry reaches no worker; after a manual version change it does
    worker_calls.clear()
    engine.finish_weight_update("step-1")
    assert worker_calls == ["has_incomplete_weight_update"]
    engine.set_weight_version("step-1")
    engine.finish_weight_update("step-1")
    assert worker_calls[-1] == "finish_weight_update"


def test_a_finished_update_is_incomplete_until_its_version_is_committed(
    monkeypatch,
):
    """Until the version is committed, the old version names the new weights,
    so the engine must not report them as committed."""
    engine = object.__new__(EngineCore)
    engine._weight_version = "default"
    engine._finished_weight_version = None
    engine._uncommitted_weight_version = None
    worker_finish_fails = False

    def collective_rpc(method: str) -> list:
        if method == "get_weight_update_state":
            return ["committed"]
        if method == "finish_weight_update" and worker_finish_fails:
            raise RuntimeError("finish_weight_update called without a matching")
        return [False]

    monkeypatch.setattr(engine, "collective_rpc", collective_rpc)

    engine.finish_weight_update("step-1")
    assert engine.get_weight_info() == ("default", "incomplete")
    engine.commit_weight_version("step-1")
    assert engine.get_weight_info() == ("step-1", "committed")

    # Another engine failed its finish, so no commit follows; nor does one
    # after a retry this engine rejects.
    engine.finish_weight_update("step-2")
    worker_finish_fails = True
    with pytest.raises(RuntimeError, match="without a matching"):
        engine.finish_weight_update("step-2")
    assert engine.get_weight_info() == ("step-1", "incomplete")

    # a manual version change names the weights
    engine.set_weight_version("manual")
    assert engine.get_weight_info() == ("manual", "committed")

    # a finish without a version commits none
    worker_finish_fails = False
    engine.finish_weight_update(None)
    assert engine.get_weight_info() == ("manual", "committed")


@pytest.mark.asyncio
async def test_no_engine_commits_a_version_another_failed_to_finish(monkeypatch):
    # Only the socket layer is replaced: fan-out is the client's own.
    client = object.__new__(DPLBAsyncMPClient)
    client.core_engines = [b"engine-0", b"engine-1"]
    calls: list[tuple[bytes, str]] = []

    async def call_engine(method: str, *args, engine: bytes):
        calls.append((engine, method))
        if method == "finish_weight_update" and engine == b"engine-1":
            raise RuntimeError("weight reload failed")

    monkeypatch.setattr(client, "_call_utility_async", call_engine)

    with pytest.raises(RuntimeError, match="weight reload failed"):
        await client.finish_weight_update_async("step-1")

    assert sorted(calls) == [
        (b"engine-0", "finish_weight_update"),
        (b"engine-1", "finish_weight_update"),
    ]
