# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.serve.fault_tolerance.api_router import router
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest

ORDER = {"instruction": "retry", "params": {}, "request_id": "round-1"}


@pytest.fixture
def engine_client() -> AsyncMock:
    return AsyncMock()


@pytest.fixture
def client(engine_client: AsyncMock) -> TestClient:
    app = FastAPI()
    app.state.engine_client = engine_client
    app.include_router(router)
    return TestClient(app)


@pytest.mark.parametrize(
    ("extra", "epoch"),
    [
        ({}, None),
        ({"ft_orchestrator_epoch": None}, None),
        ({"ft_orchestrator_epoch": 0}, 0),
        ({"ft_orchestrator_epoch": 2**63 - 1}, 2**63 - 1),
    ],
)
def test_apply_forwards_epoch(
    client: TestClient, engine_client: AsyncMock, extra: dict, epoch: int | None
) -> None:
    response = client.post("/v1/fault_tolerance/apply", json={**ORDER, **extra})

    assert response.status_code == 202
    engine_client.handle_fault.assert_awaited_once_with(
        FaultToleranceRequest(**ORDER, ft_orchestrator_epoch=epoch)
    )


@pytest.mark.parametrize("epoch", [-1, 2**63, 1.0, "1", True])
def test_apply_rejects_invalid_epoch(
    client: TestClient, engine_client: AsyncMock, epoch: object
) -> None:
    response = client.post(
        "/v1/fault_tolerance/apply", json={**ORDER, "ft_orchestrator_epoch": epoch}
    )

    assert response.status_code == 400
    assert "'ft_orchestrator_epoch'" in response.json()["detail"]
    engine_client.handle_fault.assert_not_awaited()
