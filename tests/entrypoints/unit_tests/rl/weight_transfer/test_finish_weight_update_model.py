# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for `model` selection on `POST /finish_weight_update`."""

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.rl.online.api_router import router as rl_router
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler

pytestmark = pytest.mark.cpu_test


class FakeEngineClient:
    def __init__(
        self,
        checksums: dict[str, list[dict[str, str]]] | None = None,
        conflict: str | None = None,
    ) -> None:
        self.checksums = checksums or {
            "target": [{"dp0:pp0:pcp0:tp0:w": "1"}],
            "draft": [{"draft:dp0:pp0:pcp0:tp0:w": "2"}],
            "both": [{"dp0:pp0:pcp0:tp0:w": "1", "draft:dp0:pp0:pcp0:tp0:w": "2"}],
        }
        self.conflict = conflict
        self.calls: list[tuple[str, Any]] = []

    async def finish_weight_update(self, weight_version: str | None = None) -> None:
        self.calls.append(("finish_weight_update", weight_version))

    async def collective_rpc(self, method: str, args: tuple[Any, ...] = ()) -> list:
        self.calls.append((method, args))
        if method == "weight_checker_conflict":
            return [self.conflict]
        raise AssertionError(f"Unexpected collective_rpc: {method}")

    async def compute_weight_checksums(
        self, model: str = "target"
    ) -> list[dict[str, str]]:
        self.calls.append(("compute_weight_checksums", model))
        return self.checksums[model]


def _make_client(engine: FakeEngineClient) -> TestClient:
    app = FastAPI()
    app.include_router(rl_router)
    init_exception_handler(app)
    app.state.engine_client = engine
    app.state.args = SimpleNamespace(log_error_stack=False)
    return TestClient(app)


def test_finish_weight_update_default_target_skips_conflict_rpc():
    engine = FakeEngineClient()
    resp = _make_client(engine).post(
        "/finish_weight_update",
        json={"baseline": {"dp0:pp0:pcp0:tp0:w": "9"}},
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "message": "Weight update finished",
        "match": False,
        "mismatches": ["dp0:pp0:pcp0:tp0:w"],
    }
    assert engine.calls == [
        ("finish_weight_update", None),
        ("compute_weight_checksums", "target"),
    ]


@pytest.mark.parametrize(
    "model,baseline",
    [
        ("draft", {"draft:dp0:pp0:pcp0:tp0:w": "2"}),
        (
            "both",
            {"dp0:pp0:pcp0:tp0:w": "1", "draft:dp0:pp0:pcp0:tp0:w": "2"},
        ),
    ],
)
def test_finish_weight_update_checks_draft_and_both_baselines(model, baseline):
    engine = FakeEngineClient()
    resp = _make_client(engine).post(
        "/finish_weight_update",
        json={"weight_version": "step-1", "baseline": baseline, "model": model},
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "message": "Weight update finished",
        "match": True,
        "mismatches": [],
    }
    assert engine.calls == [
        ("weight_checker_conflict", (model, False)),
        ("finish_weight_update", "step-1"),
        ("compute_weight_checksums", model),
    ]


def test_finish_weight_update_conflict_returns_409_before_finishing():
    conflict = "Weight checker requires a resident speculative draft model."
    engine = FakeEngineClient(conflict=conflict)
    resp = _make_client(engine).post(
        "/finish_weight_update",
        json={"baseline": {"draft:dp0:pp0:pcp0:tp0:w": "2"}, "model": "draft"},
    )
    assert resp.status_code == 409
    assert conflict in resp.text
    assert engine.calls == [("weight_checker_conflict", ("draft", False))]


@pytest.mark.parametrize("payload", [{"model": "invalid"}, {"model": None}])
def test_finish_weight_update_invalid_model_returns_400(payload):
    engine = FakeEngineClient()
    resp = _make_client(engine).post("/finish_weight_update", json=payload)
    assert resp.status_code == 400
    assert engine.calls == []


def test_finish_weight_update_without_baseline_skips_weight_checker():
    engine = FakeEngineClient(conflict="should not be queried")
    resp = _make_client(engine).post("/finish_weight_update", json={"model": "draft"})
    assert resp.status_code == 200
    assert resp.json() == {"message": "Weight update finished"}
    assert engine.calls == [("finish_weight_update", None)]
