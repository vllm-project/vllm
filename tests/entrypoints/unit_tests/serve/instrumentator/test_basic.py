# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from vllm.engine.protocol import EngineClient
from vllm.v1.engine.exceptions import EngineDeadError, EngineUnhealthyError


@pytest.mark.asyncio
async def test_health_check_engine_dead_error():
    # Import the health function directly to test it in isolation
    from vllm.entrypoints.serve.instrumentator.health import health

    # Create a mock request that simulates what FastAPI would provide
    mock_request = Mock(spec=Request)
    mock_app_state = Mock()
    mock_engine_client = AsyncMock()
    error = EngineDeadError()
    mock_engine_client.check_health.side_effect = error
    mock_app_state.engine_client = mock_engine_client
    mock_app_state.server = Mock()
    mock_app_state.keep_alive_on_engine_death = True
    mock_request.app.state = mock_app_state

    # Test the health function directly with our mocked request
    # This simulates what would happen if the engine dies
    with patch(
        "vllm.entrypoints.serve.instrumentator.health.terminate_if_errored"
    ) as terminate:
        response = await health(mock_request)

    # Assert that it returns 503 Service Unavailable
    assert response.status_code == 503
    terminate.assert_called_once_with(
        mock_app_state.server,
        mock_engine_client,
        keep_alive_on_engine_death=True,
        error=error,
    )


def test_health_ready_no_engine():
    """A render-only server answers the actual readiness route."""
    from vllm.entrypoints.serve.instrumentator.health import router

    app = FastAPI()
    app.state.engine_client = None
    app.include_router(router)
    with TestClient(app) as client:
        response = client.get("/ready")
    assert response.status_code == 200


class LivenessOnlyExternalClient(EngineClient):
    """Minimal third-party client without either generation health method."""

    def __init__(self, dead: bool = False):
        self.dead = dead

    @property
    def is_running(self):
        return not self.dead

    @property
    def is_stopped(self):
        return self.dead

    @property
    def errored(self):
        return self.dead

    @property
    def dead_error(self):
        return EngineDeadError()

    async def check_health(self):
        if self.dead:
            raise self.dead_error

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError

    abort = add_lora = checkpoint_prepare = checkpoint_restore = _unsupported
    checkpoint_state = do_log_stats = encode = generate = _unsupported
    is_paused = is_sleeping = is_tracing_enabled = _unsupported
    notify_kv_transfer_request_rejected = pause_generation = _unsupported
    release_kv_cache_memory = reset_encoder_cache = reset_mm_cache = _unsupported
    reset_prefix_cache = resume_generation = shutdown = sleep = _unsupported
    start_profile = stop_profile = wake_up = _unsupported


class GenerationHealthExternalClient(LivenessOnlyExternalClient):
    def __init__(self, unhealthy: bool):
        super().__init__()
        self.unhealthy = unhealthy

    async def check_health_generate(self, timeout_s: float) -> None:
        if self.unhealthy:
            raise EngineUnhealthyError("paused", reason="sleeping")


class GpuHealthExternalClient(LivenessOnlyExternalClient):
    def __init__(self, ready: bool):
        super().__init__()
        self.ready = ready

    async def check_health_gpu(self) -> bool:
        return self.ready


@pytest.mark.parametrize("unhealthy", [False, True])
def test_ready_with_external_generation_health_client(unhealthy: bool):
    """An external client implementing only generation health uses that probe."""
    from vllm.entrypoints.serve.instrumentator.health import router

    app = FastAPI()
    app.state.engine_client = GenerationHealthExternalClient(unhealthy)
    app.include_router(router)
    with TestClient(app) as client:
        expected = 503 if unhealthy else 200
        assert client.get("/health_generate").status_code == expected
        assert client.get("/ready").status_code == expected


@pytest.mark.parametrize("dead", [False, True])
def test_ready_with_external_liveness_only_client(dead: bool):
    """A client without either generation probe falls back to liveness."""
    from vllm.entrypoints.serve.instrumentator.health import router

    app = FastAPI()
    app.state.engine_client = LivenessOnlyExternalClient(dead)
    app.state.server = Mock()
    app.include_router(router)
    with TestClient(app) as client:
        assert client.get("/ready").status_code == (503 if dead else 200)


@pytest.mark.parametrize("ready", [False, True])
def test_ready_with_external_gpu_health_client(ready: bool):
    """Existing clients overriding the GPU method retain their behavior."""
    from vllm.entrypoints.serve.instrumentator.health import router

    app = FastAPI()
    app.state.engine_client = GpuHealthExternalClient(ready)
    app.include_router(router)
    with TestClient(app) as client:
        assert client.get("/ready").status_code == (200 if ready else 503)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("keep_alive", "expected_exit"), [(True, False), (False, True)]
)
async def test_health_dead_engine_respects_keep_alive(keep_alive, expected_exit):
    """Regression: `/health` observing engine death must honor keep-alive."""
    import uvicorn

    from vllm.entrypoints.serve.instrumentator.health import health

    mock_request = Mock(spec=Request)
    mock_app_state = Mock()
    mock_engine_client = AsyncMock()
    mock_engine_client.check_health.side_effect = EngineDeadError()
    mock_engine_client.should_keep_api_server_alive = False
    mock_engine_client.errored = True
    mock_engine_client.is_running = False
    mock_app_state.engine_client = mock_engine_client
    mock_app_state.keep_alive_on_engine_death = keep_alive
    server = uvicorn.Server(uvicorn.Config(app=None))
    mock_app_state.server = server
    mock_request.app.state = mock_app_state

    response = await health(mock_request)

    assert response.status_code == 503
    assert server.should_exit is expected_exit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_body"),
    [
        (EngineDeadError(), {"status": "not_ready", "reason": "engine_dead"}),
        (
            EngineUnhealthyError(
                "timed out", reason="probe_timeout", engine_ranks=[1], timeout_s=20.0
            ),
            {
                "status": "not_ready",
                "reason": "probe_timeout",
                "message": "timed out",
                "engine_ranks": [1],
                "timeout_s": 20.0,
            },
        ),
    ],
)
async def test_health_generate_response(error, expected_body):
    from vllm.entrypoints.serve.instrumentator.health import health_generate

    mock_request = Mock(spec=Request)
    mock_engine_client = AsyncMock()
    mock_engine_client.check_health_generate.side_effect = error
    mock_request.app.state.engine_client = mock_engine_client

    response = await health_generate(mock_request, timeout_s=20.0)

    assert response.status_code == 503
    assert json.loads(response.body) == expected_body
