# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.serve.fault_tolerance.api_router import router
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest

ORDER = {"instruction": "retry", "params": {}, "request_id": "round-1"}
PAIR = {"ft_orchestrator_epoch": 7, "ft_request_seq": 7}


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
    "extra",
    [
        {},
        {"ft_orchestrator_epoch": None, "ft_request_seq": None},
        {"ft_orchestrator_epoch": 0, "ft_request_seq": 2**63 - 1},
        {"ft_orchestrator_epoch": 2**63 - 1, "ft_request_seq": 0},
    ],
)
def test_apply_forwards_pair(
    client: TestClient, engine_client: AsyncMock, extra: dict
) -> None:
    response = client.post("/v1/fault_tolerance/apply", json={**ORDER, **extra})

    assert response.status_code == 202
    engine_client.handle_fault.assert_awaited_once_with(
        FaultToleranceRequest(**ORDER, **extra)
    )


@pytest.mark.parametrize("field", list(PAIR))
@pytest.mark.parametrize("value", [-1, 2**63, 1.0, "1", True])
def test_apply_rejects_invalid_pair_value(
    client: TestClient, engine_client: AsyncMock, field: str, value: object
) -> None:
    response = client.post(
        "/v1/fault_tolerance/apply", json={**ORDER, **PAIR, field: value}
    )

    assert response.status_code == 400
    assert f"'{field}'" in response.json()["detail"]
    engine_client.handle_fault.assert_not_awaited()


@pytest.mark.parametrize("field", list(PAIR))
def test_apply_rejects_half_pair(
    client: TestClient, engine_client: AsyncMock, field: str
) -> None:
    response = client.post("/v1/fault_tolerance/apply", json={**ORDER, field: 7})

    assert response.status_code == 400
    assert all(f"'{name}'" in response.json()["detail"] for name in PAIR)
    engine_client.handle_fault.assert_not_awaited()
