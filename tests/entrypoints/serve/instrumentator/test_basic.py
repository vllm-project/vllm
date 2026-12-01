# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
from http import HTTPStatus
from unittest.mock import AsyncMock, Mock

import openai
import pytest
import pytest_asyncio
import requests
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tests.utils import RemoteOpenAIServer
from vllm import envs
from vllm.engine.protocol import EngineClient
from vllm.v1.engine.exceptions import EngineDeadError, EngineUnhealthyError
from vllm.version import __version__ as VLLM_VERSION

MODEL_NAME = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def server_args(request: pytest.FixtureRequest) -> list[str]:
    """Provide extra arguments to the server via indirect parametrization.

    Usage:

    >>> @pytest.mark.parametrize(
    >>>     "server_args",
    >>>     [
    >>>         ["--max-model-len", "10100"],
    >>>         [
    >>>             "--model=NousResearch/Hermes-3-Llama-3.1-70B",
    >>>             "--enable-auto-tool-choice",
    >>>         ],
    >>>     ],
    >>>     indirect=True,
    >>> )
    >>> def test_foo(server, client):
    >>>     ...

    This will run `test_foo` twice with servers with:
    - `--max-model-len 10100`
    - `--model=NousResearch/Hermes-3-Llama-3.1-70B --enable-auto-tool-choice`.

    """
    if not hasattr(request, "param"):
        return []

    val = request.param

    if isinstance(val, str):
        return [val]

    return request.param


@pytest.fixture(scope="module")
def server(server_args):
    args = [
        # use half precision for speed and memory savings in CI environment
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--enforce-eager",
        "--max-num-seqs",
        "128",
        *server_args,
    ]

    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server):
    async with server.get_async_client() as async_client:
        yield async_client


@pytest.mark.asyncio
async def test_show_version(server: RemoteOpenAIServer):
    response = requests.get(server.url_for("version"))
    response.raise_for_status()

    payload = response.json()
    assert payload["version"] == VLLM_VERSION
    if envs.VLLM_USE_RUST_FRONTEND:
        assert payload["rust_frontend_version"] == VLLM_VERSION


@pytest.mark.asyncio
async def test_check_health(server: RemoteOpenAIServer):
    response = requests.get(server.url_for("health"))

    assert response.status_code == HTTPStatus.OK


@pytest.mark.asyncio
@pytest.mark.skipif(
    envs.VLLM_USE_RUST_FRONTEND,
    reason="/ready is not implemented in the Rust frontend",
)
async def test_check_ready(server: RemoteOpenAIServer):
    response = requests.get(server.url_for("ready"), timeout=30)

    assert response.status_code == HTTPStatus.OK


@pytest.mark.parametrize(
    "server_args",
    [
        pytest.param(["--max-model-len", "10100"]),
    ],
    indirect=True,
)
@pytest.mark.asyncio
async def test_request_cancellation(server: RemoteOpenAIServer):
    # clunky test: send an ungodly amount of load in with short timeouts
    # then ensure that it still responds quickly afterwards

    chat_input = [{"role": "user", "content": "Write a long story"}]
    client = server.get_async_client(timeout=0.5)
    tasks = []
    # Request about 2 million tokens
    for _ in range(200):
        task = asyncio.create_task(
            client.chat.completions.create(
                messages=chat_input,
                model=MODEL_NAME,
                max_tokens=10000,
                extra_body={"min_tokens": 10000},
                temperature=0.0,
            )
        )
        tasks.append(task)

    done, pending = await asyncio.wait(tasks, return_when=asyncio.ALL_COMPLETED)

    # Make sure all requests were sent to the server and timed out
    # (We don't want to hide other errors like 400s that would invalidate this
    # test)
    assert len(pending) == 0
    for d in done:
        with pytest.raises(openai.APITimeoutError):
            d.result()

    # If the server had not cancelled all the other requests, then it would not
    # be able to respond to this one within the timeout
    client = server.get_async_client(timeout=5)
    response = await client.chat.completions.create(
        messages=chat_input, model=MODEL_NAME, max_tokens=10, temperature=0.0
    )

    assert len(response.choices) == 1


@pytest.mark.asyncio
async def test_request_wrong_content_type(server: RemoteOpenAIServer):
    chat_input = [{"role": "user", "content": "Write a long story"}]
    client = server.get_async_client()

    with pytest.raises(openai.APIStatusError):
        await client.chat.completions.create(
            messages=chat_input,
            model=MODEL_NAME,
            max_tokens=10000,
            extra_headers={"Content-Type": "application/x-www-form-urlencoded"},
        )


@pytest.mark.parametrize(
    "server_args",
    [pytest.param(["--enable-server-load-tracking"], id="enable-server-load-tracking")],
    indirect=True,
)
@pytest.mark.asyncio
async def test_server_load(server: RemoteOpenAIServer):
    # Check initial server load
    response = requests.get(server.url_for("load"))
    assert response.status_code == HTTPStatus.OK
    assert response.json().get("server_load") == 0

    def make_long_completion_request():
        return requests.post(
            server.url_for("v1/completions"),
            headers={"Content-Type": "application/json"},
            json={
                "prompt": "Give me a long story",
                "max_tokens": 1000,
                "temperature": 0,
            },
        )

    # Start the completion request in a background thread.
    completion_future = asyncio.create_task(
        asyncio.to_thread(make_long_completion_request)
    )

    # Give a short delay to ensure the request has started.
    await asyncio.sleep(0.1)

    # Check server load while the completion request is running.
    response = requests.get(server.url_for("load"))
    assert response.status_code == HTTPStatus.OK
    assert response.json().get("server_load") == 1

    # Wait for the completion request to finish.
    await completion_future
    await asyncio.sleep(0.1)

    # Check server load after the completion request has finished.
    response = requests.get(server.url_for("load"))
    assert response.status_code == HTTPStatus.OK
    assert response.json().get("server_load") == 0


@pytest.mark.asyncio
async def test_health_check_engine_dead_error():
    # Import the health function directly to test it in isolation
    from vllm.entrypoints.serve.instrumentator.health import health

    # Create a mock request that simulates what FastAPI would provide
    mock_request = Mock(spec=Request)
    mock_app_state = Mock()
    mock_engine_client = AsyncMock()
    mock_engine_client.check_health.side_effect = EngineDeadError()
    mock_app_state.engine_client = mock_engine_client
    mock_request.app.state = mock_app_state

    # Test the health function directly with our mocked request
    # This simulates what would happen if the engine dies
    response = await health(mock_request)

    # Assert that it returns 503 Service Unavailable
    assert response.status_code == 503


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
