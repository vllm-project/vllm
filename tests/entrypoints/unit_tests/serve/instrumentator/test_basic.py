# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import Request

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
    mock_request.app.state.draining = False

    response = await health_generate(mock_request, timeout_s=20.0)

    assert response.status_code == 503
    assert json.loads(response.body) == expected_body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("draining_before", "probe_result", "probe_calls"),
    [
        pytest.param(True, None, 0, id="draining-before-probe"),
        pytest.param(False, None, 1, id="draining-during-passing-probe"),
        pytest.param(
            False,
            EngineUnhealthyError("timed out", reason="probe_timeout"),
            1,
            id="draining-during-failing-probe",
        ),
        pytest.param(False, RuntimeError("probe"), 1, id="draining-during-probe-error"),
    ],
)
async def test_health_generate_reports_draining(
    draining_before, probe_result, probe_calls
):
    """A draining server fails `/health_generate`, including when draining
    begins while the probe runs."""
    from vllm.entrypoints.serve.instrumentator.health import health_generate

    mock_request = Mock(spec=Request)
    state = mock_request.app.state
    state.draining = draining_before

    async def probe(timeout_s: float) -> None:
        state.draining = True
        if probe_result is not None:
            raise probe_result

    mock_engine_client = AsyncMock()
    mock_engine_client.check_health_generate.side_effect = probe
    state.engine_client = mock_engine_client

    response = await health_generate(mock_request, timeout_s=20.0)

    assert response.status_code == 503
    assert json.loads(response.body) == {"status": "not_ready", "reason": "draining"}
    assert mock_engine_client.check_health_generate.await_count == probe_calls


@pytest.mark.asyncio
async def test_health_generate_render_server_reports_draining():
    from vllm.entrypoints.serve.instrumentator.health import health_generate

    mock_request = Mock(spec=Request)
    mock_request.app.state.engine_client = None
    mock_request.app.state.draining = False
    assert (await health_generate(mock_request, timeout_s=20.0)).status_code == 200

    mock_request.app.state.draining = True
    response = await health_generate(mock_request, timeout_s=20.0)
    assert response.status_code == 503
    assert json.loads(response.body) == {"status": "not_ready", "reason": "draining"}
