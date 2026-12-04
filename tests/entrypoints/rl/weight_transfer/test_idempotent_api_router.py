# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for version-idempotent weight-transfer routes and 3-state /weight_info."""

from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.rl.online.api_router import router


class _FakeRLClient:
    def __init__(self) -> None:
        self.errored = False
        self.version = "v0"
        self.incomplete = False
        self.starts: list[tuple[bool, str | None]] = []
        self.finishes: list[str | None] = []

    async def start_weight_update(self, weight_version: str | None = None) -> None:
        self.starts.append((False, weight_version))
        self.incomplete = True

    async def start_draft_weight_update(
        self, weight_version: str | None = None
    ) -> None:
        self.starts.append((True, weight_version))
        self.incomplete = True

    async def finish_weight_update(self, weight_version: str | None = None) -> None:
        self.finishes.append(weight_version)
        self.incomplete = False
        if weight_version is not None:
            self.version = weight_version

    async def get_weight_version(self) -> str:
        return self.version

    async def collective_rpc(self, method: str, *args: Any, **kwargs: Any) -> list[Any]:
        assert method == "has_incomplete_weight_update"
        return [False, self.incomplete]


def _make_test_client() -> tuple[TestClient, _FakeRLClient]:
    app = FastAPI()
    fake = _FakeRLClient()
    app.state = SimpleNamespace(engine_client=fake)
    app.include_router(router)
    return TestClient(app), fake


def test_start_and_finish_routes_accept_empty_and_versioned_bodies() -> None:
    http, fake = _make_test_client()

    # Empty-body legacy compatibility
    r0 = http.post("/start_weight_update")
    assert r0.status_code == 200
    assert r0.json() == {"message": "Weight update started"}

    f0 = http.post("/finish_weight_update")
    assert f0.status_code == 200
    assert f0.json()["status"] == "COMMITTED"

    # Versioned start (target + draft) & finish
    r1 = http.post("/start_weight_update", json={"weight_version": "step-10"})
    assert r1.status_code == 200
    assert r1.json()["weight_version"] == "step-10"

    d1 = http.post("/start_draft_weight_update", json={"weight_version": "step-10"})
    assert d1.status_code == 200
    assert d1.json()["weight_version"] == "step-10"

    f1 = http.post("/finish_weight_update", json={"weight_version": "step-10"})
    assert f1.status_code == 200
    assert f1.json() == {
        "message": "Weight update finished",
        "status": "COMMITTED",
        "weight_version": "step-10",
    }
    assert fake.starts == [(False, None), (False, "step-10"), (True, "step-10")]
    assert fake.finishes == [None, "step-10"]


def test_weight_info_reports_three_state_status() -> None:
    http, fake = _make_test_client()

    # 1. Clean committed state
    info = http.get("/weight_info")
    assert info.status_code == 200
    assert info.json() == {
        "weight_version": "v0",
        "has_incomplete_weight_update": False,
        "status": "COMMITTED",
    }

    # 2. Mid-update / failed incomplete state
    http.post("/start_weight_update", json={"weight_version": "v1"})
    info_inc = http.get("/weight_info")
    assert info_inc.status_code == 200
    assert info_inc.json() == {
        "weight_version": "v0",
        "has_incomplete_weight_update": True,
        "status": "INCOMPLETE",
    }

    # 3. DP multi-engine state where only DP rank 1 has an incomplete update
    fake.incomplete = False

    async def _fake_call_all(method: str, *args: Any) -> list[list[bool]]:
        assert method == "collective_rpc"
        assert args[0] == "has_incomplete_weight_update"
        return [[False], [True]]

    fake.engine_core = SimpleNamespace(call_utility_all_async=_fake_call_all)  # type: ignore[attr-defined]
    info_dp = http.get("/weight_info")
    assert info_dp.status_code == 200
    assert info_dp.json() == {
        "weight_version": "v0",
        "has_incomplete_weight_update": True,
        "status": "INCOMPLETE",
    }

    # 4. Poisoned / errored engine state
    fake.errored = True
    info_err = http.get("/weight_info")
    assert info_err.status_code == 200
    assert info_err.json() == {
        "weight_version": None,
        "has_incomplete_weight_update": True,
        "status": "POISONED",
    }
