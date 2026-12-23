# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify /finish_weight_update withholds commit until baseline matches."""

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.rl.online.api_router import router as rl_router
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler

pytestmark = pytest.mark.cpu_test


class _RecordingEngine:
    def __init__(
        self,
        worker_checksums: list[dict[str, str]],
        *,
        is_draft: bool = False,
    ) -> None:
        self.worker_checksums = worker_checksums
        self.is_draft = is_draft
        self.calls: list[tuple[Any, ...]] = []

    async def finish_weight_update(self, weight_version: str | None = None) -> None:
        self.calls.append(("finish_weight_update", weight_version))

    async def collective_rpc(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
    ) -> list[Any]:
        self.calls.append(("collective_rpc", method, args, kwargs))
        if method == "finish_weight_update":
            return [self.is_draft]
        return [None]

    async def compute_weight_checksums(
        self, model: str = "target"
    ) -> list[dict[str, str]]:
        self.calls.append(("compute_weight_checksums", model))
        return self.worker_checksums

    async def update_weight_version(self, new_version: str) -> None:
        self.calls.append(("update_weight_version", new_version))


def _make_client(
    worker_checksums: list[dict[str, str]],
    **kwargs: Any,
) -> tuple[TestClient, _RecordingEngine]:
    app = FastAPI()
    app.include_router(rl_router)
    init_exception_handler(app)
    engine = _RecordingEngine(worker_checksums, **kwargs)
    app.state.engine_client = engine
    app.state.args = SimpleNamespace(log_error_stack=False)
    return TestClient(app, raise_server_exceptions=False), engine


def test_finish_without_baseline_commits_directly():
    client, engine = _make_client([{"dp0:w": "1"}])
    response = client.post("/finish_weight_update", json={"weight_version": "v2"})
    assert response.status_code == 200
    assert response.json() == {"message": "Weight update finished"}
    assert engine.calls == [
        ("finish_weight_update", None),
        ("update_weight_version", "v2"),
    ]


def test_finish_with_matching_baseline_confirms_and_advances_version():
    client, engine = _make_client([{"dp0:w": "1"}])
    response = client.post(
        "/finish_weight_update",
        json={"weight_version": "v2", "baseline": {"dp0:w": "1"}},
    )
    assert response.status_code == 200
    assert response.json() == {
        "message": "Weight update finished",
        "match": True,
        "mismatches": [],
    }
    assert engine.calls == [
        ("collective_rpc", "finish_weight_update", (), {"keep_incomplete": True}),
        ("compute_weight_checksums", "target"),
        ("collective_rpc", "confirm_weight_update", (False,), None),
        ("update_weight_version", "v2"),
    ]


def test_finish_with_mismatched_baseline_withholds_confirm_and_version():
    client, engine = _make_client([{"dp0:w": "1"}])
    response = client.post(
        "/finish_weight_update",
        json={"weight_version": "v2", "baseline": {"dp0:w": "9"}},
    )
    assert response.status_code == 200
    assert response.json() == {
        "message": "Weight update finished",
        "match": False,
        "mismatches": ["dp0:w"],
    }
    assert engine.calls == [
        ("collective_rpc", "finish_weight_update", (), {"keep_incomplete": True}),
        ("compute_weight_checksums", "target"),
    ]


def test_finish_with_duplicate_checksum_keys_withholds_confirm_and_version():
    client, engine = _make_client([{"dp0:w": "1"}, {"dp0:w": "1"}])
    response = client.post(
        "/finish_weight_update",
        json={"weight_version": "v2", "baseline": {"dp0:w": "1"}},
    )
    assert response.status_code == 500
    assert engine.calls == [
        ("collective_rpc", "finish_weight_update", (), {"keep_incomplete": True}),
        ("compute_weight_checksums", "target"),
    ]


def test_finish_draft_with_matching_baseline_checks_draft_and_confirms():
    client, engine = _make_client([{"draft:dp0:w": "2"}], is_draft=True)
    response = client.post(
        "/finish_weight_update",
        json={"weight_version": "v3", "baseline": {"draft:dp0:w": "2"}},
    )
    assert response.status_code == 200
    assert response.json() == {
        "message": "Weight update finished",
        "match": True,
        "mismatches": [],
    }
    assert engine.calls == [
        ("collective_rpc", "finish_weight_update", (), {"keep_incomplete": True}),
        ("compute_weight_checksums", "draft"),
        ("collective_rpc", "confirm_weight_update", (True,), None),
        ("update_weight_version", "v3"),
    ]


def test_finish_draft_with_target_baseline_reports_mismatch_without_commit():
    client, engine = _make_client([{"draft:dp0:w": "2"}], is_draft=True)
    response = client.post(
        "/finish_weight_update",
        json={"weight_version": "v3", "baseline": {"dp0:w": "1"}},
    )
    assert response.status_code == 200
    assert response.json() == {
        "message": "Weight update finished",
        "match": False,
        "mismatches": ["dp0:w", "draft:dp0:w"],
    }
    assert engine.calls == [
        ("collective_rpc", "finish_weight_update", (), {"keep_incomplete": True}),
        ("compute_weight_checksums", "draft"),
    ]
