# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient
from prometheus_client import CollectorRegistry

from vllm.entrypoints.launchers.api_server.entry import build_app


@pytest.fixture(scope="module")
def should_do_global_cleanup_after_test() -> bool:
    # This suite never initializes distributed/accelerator state.
    return False


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _build_args(api_key: list[str] | None = None) -> Namespace:
    """Minimal args for `build_app`; avoids `make_arg_parser` device probing."""
    return Namespace(
        disable_fastapi_docs=True,
        enable_offline_docs=False,
        root_path=None,
        allowed_origins=["*"],
        allow_credentials=False,
        allowed_methods=["*"],
        allowed_headers=["*"],
        api_key=api_key,
        enable_request_id_headers=False,
        enable_fault_tolerance=False,
        middleware=[],
        log_error_stack=False,
    )


def _make_app(
    *,
    api_key: list[str] | None = None,
    is_kv_consumer: bool = True,
    has_kv_config: bool = True,
    data_parallel_size: int = 4,
    data_parallel_size_local: int = 2,
    local_engines_only: bool = False,
):
    import vllm.entrypoints.serve.instrumentator.metrics as metrics_mod

    registry = CollectorRegistry()
    original = metrics_mod.get_prometheus_registry
    metrics_mod.get_prometheus_registry = lambda: registry
    try:
        app = build_app(_build_args(api_key=api_key), supported_tasks=("generate",))
    finally:
        metrics_mod.get_prometheus_registry = original

    app.state.engine_client = SimpleNamespace(
        notify_kv_transfer_request_rejected=AsyncMock(),
        generate=AsyncMock(),
    )
    app.state.vllm_config = SimpleNamespace(
        kv_transfer_config=(
            SimpleNamespace(is_kv_consumer=is_kv_consumer) if has_kv_config else None
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=data_parallel_size,
            data_parallel_size_local=data_parallel_size_local,
            local_engines_only=local_engines_only,
        ),
    )
    return app


@pytest.fixture
def app():
    return _make_app()


@pytest.mark.anyio
async def test_reject_enqueues_cleanup_without_generation(app):
    descriptor = {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "remote_request_id": "p-id",
        "remote_block_ids": [[1], [2]],
    }
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/kv_transfer/reject",
            json={"request_id": "req-external-123", "kv_transfer_params": descriptor},
            headers={"X-data-parallel-rank": "3"},
        )
    assert response.status_code == 202
    call = app.state.engine_client.notify_kv_transfer_request_rejected.await_args
    assert call.args[0].startswith("kv-reject-")
    assert call.args[0] != "req-external-123"
    assert call.args[1] == descriptor
    assert call.kwargs == {"data_parallel_rank": 3}
    app.state.engine_client.generate.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "descriptor",
    [
        {},
        {"do_remote_prefill": False},
        {"do_remote_prefill": True, "do_remote_decode": True},
    ],
)
async def test_reject_refuses_non_consumer_requests(app, descriptor):
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/kv_transfer/reject", json={"kv_transfer_params": descriptor}
        )
    assert response.status_code == 400
    payload = response.json()
    assert payload["error"]["code"] == 400
    assert payload["error"]["type"] == "Bad Request"
    app.state.engine_client.notify_kv_transfer_request_rejected.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("local_engines_only", "rank_header", "expected_status"),
    [
        (False, "-1", 400),
        (False, "3", 202),
        (False, "4", 400),
        (True, "1", 202),
        (True, "2", 400),
    ],
)
async def test_reject_validates_dp_rank_bounds(
    local_engines_only: bool, rank_header: str, expected_status: int
):
    app = _make_app(
        data_parallel_size=4,
        data_parallel_size_local=2,
        local_engines_only=local_engines_only,
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/kv_transfer/reject",
            json={"kv_transfer_params": {"do_remote_prefill": True}},
            headers={"X-data-parallel-rank": rank_header},
        )
    assert response.status_code == expected_status
    if expected_status == 400:
        payload = response.json()
        assert payload["error"]["code"] == 400
        assert payload["error"]["type"] == "Bad Request"
        app.state.engine_client.notify_kv_transfer_request_rejected.assert_not_called()
    else:
        call = app.state.engine_client.notify_kv_transfer_request_rejected.await_args
        assert call.kwargs == {"data_parallel_rank": int(rank_header)}


@pytest.mark.anyio
async def test_reject_requires_connector():
    app = _make_app(has_kv_config=False)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/kv_transfer/reject",
            json={"kv_transfer_params": {"do_remote_prefill": True}},
        )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == 409
    app.state.engine_client.notify_kv_transfer_request_rejected.assert_not_called()


@pytest.mark.anyio
async def test_reject_refuses_producer_role():
    app = _make_app(is_kv_consumer=False)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/kv_transfer/reject",
            json={"kv_transfer_params": {"do_remote_prefill": True}},
        )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == 409
    app.state.engine_client.notify_kv_transfer_request_rejected.assert_not_called()


@pytest.mark.anyio
async def test_reject_uses_standard_api_authentication():
    app = _make_app(api_key=["test-secret"])
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        body = {"kv_transfer_params": {"do_remote_prefill": True}}
        denied = await client.post("/v1/kv_transfer/reject", json=body)
        assert denied.status_code == 401
        app.state.engine_client.notify_kv_transfer_request_rejected.assert_not_called()

        accepted = await client.post(
            "/v1/kv_transfer/reject",
            json=body,
            headers={"Authorization": "Bearer test-secret"},
        )
        assert accepted.status_code == 202


@pytest.mark.anyio
async def test_cleanup_failure_is_not_acknowledged(app):
    app.state.engine_client.notify_kv_transfer_request_rejected.side_effect = (
        RuntimeError("engine unavailable")
    )
    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/kv_transfer/reject",
            json={"kv_transfer_params": {"do_remote_prefill": True}},
        )
    assert response.status_code != 202
    assert response.status_code == 500
    assert response.json()["error"]["code"] == 500
