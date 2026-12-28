# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integration tests for shutdown behavior, timeout, and signal handling."""

import asyncio
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import openai
import psutil
import pytest
from fastapi import Request
from prometheus_client.parser import text_string_to_metric_families

from tests.utils import RemoteOpenAIServer, find_server_process
from vllm import envs
from vllm.entrypoints.serve.instrumentator.health import health
from vllm.utils.network_utils import get_open_port

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"

# GPU initialization might take take longer
_SERVER_STARTUP_TIMEOUT = 120
_PROCESS_EXIT_TIMEOUT = 15
_SHUTDOWN_DETECTION_TIMEOUT = 10
_CHILD_CLEANUP_TIMEOUT = 10
_INFLIGHT_REQUEST_START_TIMEOUT = 5
_INFLIGHT_REQUEST_POLL_INTERVAL = 0.1
_ABORT_CLIENT_TIMEOUT = 3


def _get_child_pids(parent_pid: int) -> list[int]:
    try:
        parent = psutil.Process(parent_pid)
        return [c.pid for c in parent.children(recursive=True)]
    except psutil.NoSuchProcess:
        return []


async def _assert_children_cleaned_up(
    child_pids: list[int],
    timeout: float = _CHILD_CLEANUP_TIMEOUT,
):
    """Wait for child processes to exit and fail if any remain."""
    if not child_pids:
        return

    deadline = time.time() + timeout
    while time.time() < deadline:
        still_alive = []
        for pid in child_pids:
            try:
                p = psutil.Process(pid)
                if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                    still_alive.append(pid)
            except psutil.NoSuchProcess:
                pass
        if not still_alive:
            return
        await asyncio.sleep(0.5)

    pytest.fail(
        f"Child processes {still_alive} still alive after {timeout}s. "
        f"Process cleanup may not be working correctly."
    )


def _wait_for_server_exit(proc: subprocess.Popen, timeout: float) -> None:
    """Children such as multiprocessing's resource_tracker only exit after the
    server process does, so wait for it before checking them."""
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f"Server did not exit within {timeout}s")


@dataclass(slots=True)
class ShutdownState:
    got_503: bool = False
    got_500: bool = False
    # Requests completed (not aborted) after SIGTERM.
    requests_after_sigterm: int = 0
    aborted_requests: int = 0
    connection_errors: int = 0
    inflight_requests: int = 0
    stop_requesting: bool = False
    errors: list[str] = field(default_factory=list)


async def _concurrent_request_loop(
    client: openai.AsyncOpenAI,
    state: ShutdownState,
    sigterm_sent: asyncio.Event | None = None,
    concurrency: int = 10,
):
    """Run multiple concurrent requests to keep the server busy."""

    async def single_request():
        while not state.stop_requesting:
            try:
                state.inflight_requests += 1
                response = await client.completions.create(
                    model=MODEL_NAME,
                    prompt="Write a story: ",
                    max_tokens=200,
                )
                if any(choice.finish_reason == "abort" for choice in response.choices):
                    state.aborted_requests += 1
                elif sigterm_sent is not None and sigterm_sent.is_set():
                    state.requests_after_sigterm += 1
            except openai.APIStatusError as e:
                if e.status_code == 503:
                    state.got_503 = True
                elif e.status_code == 500:
                    state.got_500 = True
                else:
                    state.errors.append(f"API error: {e}")
            except (openai.APIConnectionError, httpx.RemoteProtocolError):
                state.connection_errors += 1
                if sigterm_sent is not None and sigterm_sent.is_set():
                    break
            except Exception as e:
                state.errors.append(f"Unexpected error: {e}")
                break
            finally:
                state.inflight_requests -= 1
            await asyncio.sleep(0.01)

    tasks = [asyncio.create_task(single_request()) for _ in range(concurrency)]
    try:
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()


def _num_running_requests(metrics_text: str) -> float:
    """Sum `vllm:num_requests_running` across the server's label sets."""
    total = 0.0
    for family in text_string_to_metric_families(metrics_text):
        if family.name == "vllm:num_requests_running":
            for sample in family.samples:
                if sample.name == "vllm:num_requests_running":
                    total += sample.value
    return total


async def _wait_for_running_request(
    metrics_url: str,
    timeout: float = _INFLIGHT_REQUEST_START_TIMEOUT,
) -> float:
    """Wait until the server reports a running request, returning the delay.

    `ShutdownState.inflight_requests` is incremented before the HTTP call is
    awaited, so it only shows that a client coroutine started. Draining can
    only complete work the engine has already admitted, so synchronize on the
    server's own scheduler gauge instead.
    """
    start = time.monotonic()
    deadline = start + timeout
    async with httpx.AsyncClient() as metrics_client:
        while time.monotonic() < deadline:
            response = await metrics_client.get(metrics_url)
            response.raise_for_status()
            if _num_running_requests(response.text) > 0:
                return time.monotonic() - start
            await asyncio.sleep(_INFLIGHT_REQUEST_POLL_INTERVAL)
    raise AssertionError(f"No request reached the running state within {timeout}s")


@pytest.mark.skip_rust_frontend(
    "the test launches the Python API server entry directly"
)
@pytest.mark.asyncio
async def test_shutdown_on_engine_failure(tmp_path: Path):
    """Verify that API returns connection error when server process is killed.

    Starts a vLLM server, kills it to simulate a crash, then verifies that
    subsequent API calls fail appropriately.
    """
    port = get_open_port()

    # Redirect server output to a file rather than a pipe: nothing drains the
    # pipes while we poll for startup, so a server that writes more than the
    # pipe buffer holds would block on write and never become ready.
    server_log = tmp_path / "server.log"
    with server_log.open("wb") as log_file:
        proc = subprocess.Popen(
            [
                # dtype, max-len etc set so that this can run in CI
                sys.executable,
                "-m",
                "vllm.entrypoints.launchers.api_server.entry",
                "--model",
                MODEL_NAME,
                "--dtype",
                "bfloat16",
                "--max-model-len",
                "128",
                "--enforce-eager",
                "--port",
                str(port),
                "--gpu-memory-utilization",
                "0.05",
                "--max-num-seqs",
                "2",
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN),
        )

    # Wait for server startup
    start_time = time.time()
    client = openai.AsyncOpenAI(
        base_url=f"http://localhost:{port}/v1",
        api_key="dummy",
        max_retries=0,
        timeout=10,
    )

    # Poll until server is ready
    while time.time() - start_time < _SERVER_STARTUP_TIMEOUT:
        try:
            await client.completions.create(
                model=MODEL_NAME, prompt="Hello", max_tokens=1
            )
            break
        except Exception:
            time.sleep(0.5)
            if proc.poll() is not None:
                pytest.fail(
                    f"Server died during startup: {proc.returncode}\n"
                    f"{server_log.read_text(errors='replace')}"
                )
    else:
        proc.terminate()
        proc.wait(timeout=_PROCESS_EXIT_TIMEOUT)
        pytest.fail(
            f"Server failed to start in {_SERVER_STARTUP_TIMEOUT} seconds\n"
            f"{server_log.read_text(errors='replace')}"
        )

    # Kill server to simulate crash
    proc.terminate()
    time.sleep(1)

    # Verify API calls now fail
    with pytest.raises((openai.APIConnectionError, openai.APIStatusError)):
        await client.completions.create(
            model=MODEL_NAME, prompt="This should fail", max_tokens=1
        )

    return_code = proc.wait(timeout=_PROCESS_EXIT_TIMEOUT)
    assert return_code is not None


class HealthThenTerminate:
    """Keep the probe in flight until it has written the 503 and sent SIGTERM."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/health-and-terminate":
            await self.app(scope, receive, send)
            return
        title = f"{envs.VLLM_PROCESS_NAME_PREFIX}::EngineCore"
        (engine,) = [
            p for p in psutil.Process().children() if p.cmdline()[:1] == [title]
        ]
        engine.kill()
        request = Request(scope, receive)
        async with asyncio.timeout(_SHUTDOWN_DETECTION_TIMEOUT):
            while (response := await health(request)).status_code != 503:
                await asyncio.sleep(0.01)
        await response(scope, receive, send)
        print("Health returned 503; sending SIGTERM", flush=True)
        signal.raise_signal(signal.SIGTERM)


@pytest.mark.skip_rust_frontend("requires Python ASGI middleware")
def test_shutdown_on_engine_failure_after_health_check():
    """SIGTERM after a failed health check preserves the EngineCore failure."""
    args = [
        "--dtype=float16",
        "--max-model-len=128",
        "--enforce-eager",
        "--gpu-memory-utilization=0.1",
        "--max-num-seqs=2",
        "--middleware",
        f"{__name__}.HealthThenTerminate",
    ]
    repo_root = str(Path(__file__).resolve().parents[4])
    pythonpath = os.pathsep.join(filter(None, (repo_root, os.getenv("PYTHONPATH"))))
    with (
        RemoteOpenAIServer(
            MODEL_NAME,
            args,
            env_dict={
                "PYTHONPATH": pythonpath,
                "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH": "0",
            },
        ) as server,
        httpx.Client(
            timeout=_SHUTDOWN_DETECTION_TIMEOUT + 2, trust_env=False
        ) as client,
    ):
        process = server.proc
        assert client.get(server.url_for("health-and-terminate")).status_code == 503
        status = process.wait(timeout=_PROCESS_EXIT_TIMEOUT)
        print(f"EngineCore SIGKILL -> /health 503 -> API SIGTERM -> exit {status}")
        assert status == 1


@pytest.mark.asyncio
async def test_wait_timeout_completes_requests():
    """Verify wait timeout: new requests rejected, in-flight requests complete."""
    shutdown_timeout = 30
    server_args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "256",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.05",
        "--max-num-seqs",
        "4",
        "--shutdown-timeout",
        str(shutdown_timeout),
    ]

    with RemoteOpenAIServer(MODEL_NAME, server_args) as remote_server:
        client = remote_server.get_async_client()
        proc = remote_server.proc
        child_pids = _get_child_pids(proc.pid)

        state = ShutdownState()
        sigterm_sent = asyncio.Event()

        request_task = asyncio.create_task(
            _concurrent_request_loop(client, state, sigterm_sent, concurrency=10)
        )

        try:
            # Drain can only complete requests the engine already admitted, so
            # wait for the server to report one instead of guessing with a sleep.
            admission_delay = await _wait_for_running_request(
                remote_server.url_for("metrics")
            )
            proc.send_signal(signal.SIGTERM)
            sigterm_sent.set()

            await asyncio.wait_for(request_task, timeout=_SHUTDOWN_DETECTION_TIMEOUT)
        except TimeoutError:
            pass
        finally:
            state.stop_requesting = True
            if not request_task.done():
                request_task.cancel()
            await asyncio.gather(request_task, return_exceptions=True)

        # wait timeout should complete in-flight requests
        assert state.requests_after_sigterm > 0, (
            f"Wait timeout should complete in-flight requests. "
            f"admission_delay: {admission_delay:.3f}s, "
            f"503: {state.got_503}, 500: {state.got_500}, "
            f"conn_errors: {state.connection_errors}, errors: {state.errors}"
        )
        # server must stop accepting new requests (503, 500, or connection close)
        assert state.got_503 or state.got_500 or state.connection_errors > 0, (
            f"Server should stop accepting requests. "
            f"completed: {state.requests_after_sigterm}, errors: {state.errors}"
        )

        _wait_for_server_exit(proc, shutdown_timeout)
        await _assert_children_cleaned_up(child_pids)


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_for_engine_idle", [0.0, 2.0])
async def test_abort_timeout_exits_within_cleanup_grace(
    wait_for_engine_idle: float,
):
    server_args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "256",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.05",
        "--max-num-seqs",
        "4",
        "--shutdown-timeout",
        "0",
    ]

    with RemoteOpenAIServer(MODEL_NAME, server_args) as remote_server:
        proc = remote_server.proc
        child_pids = _get_child_pids(proc.pid)

        if wait_for_engine_idle > 0:
            client = remote_server.get_async_client()
            # Send requests to ensure engine is fully initialized
            for _ in range(2):
                await client.completions.create(
                    model=MODEL_NAME,
                    prompt="Test request: ",
                    max_tokens=10,
                )
            # Wait for engine to become idle
            await asyncio.sleep(wait_for_engine_idle)

        proc.send_signal(signal.SIGTERM)

        # A zero request timeout aborts requests immediately, but process
        # teardown may still use the platform-specific resource cleanup grace.
        termination_timeout = remote_server._get_process_termination_timeout()
        try:
            proc.wait(timeout=termination_timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
            pytest.fail(
                "Process did not exit within the resource cleanup grace "
                f"({termination_timeout}s)"
            )

        assert proc.returncode in (0, -15, None), f"Unexpected: {proc.returncode}"

        await _assert_children_cleaned_up(child_pids)


@pytest.mark.asyncio
async def test_wait_timeout_with_short_duration():
    """Verify server exits cleanly with a short wait timeout."""
    wait_timeout = 3
    server_args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "256",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.05",
        "--max-num-seqs",
        "4",
        "--shutdown-timeout",
        str(wait_timeout),
    ]

    with RemoteOpenAIServer(MODEL_NAME, server_args) as remote_server:
        client = remote_server.get_async_client()
        proc = remote_server.proc
        child_pids = _get_child_pids(proc.pid)

        state = ShutdownState()
        request_task = asyncio.create_task(
            _concurrent_request_loop(client, state, concurrency=3)
        )

        await asyncio.sleep(0.5)

        start_time = time.time()
        proc.send_signal(signal.SIGTERM)

        # server should exit within wait_timeout + buffer
        max_wait = wait_timeout + 15
        for _ in range(int(max_wait * 10)):
            if proc.poll() is not None:
                break
            time.sleep(0.1)

        exit_time = time.time() - start_time

        state.stop_requesting = True
        if not request_task.done():
            request_task.cancel()
        await asyncio.gather(request_task, return_exceptions=True)

        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
            pytest.fail(f"Process did not exit within {max_wait}s after SIGTERM")

        assert exit_time < wait_timeout + 10, (
            f"Took too long to exit ({exit_time:.1f}s), expected <{wait_timeout + 10}s"
        )
        assert proc.returncode in (0, -15, None), f"Unexpected: {proc.returncode}"

        await _assert_children_cleaned_up(child_pids)


@pytest.mark.skip_rust_frontend(
    "closes in-flight connections at the drain deadline instead of returning aborts"
)
@pytest.mark.asyncio
async def test_wait_timeout_aborts_requests_past_deadline():
    """Verify a request still running at the drain deadline ends with
    finish_reason='abort' and the server exits within the budget."""
    wait_timeout = 2
    server_args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.05",
        "--max-num-seqs",
        "4",
        "--shutdown-timeout",
        str(wait_timeout),
    ]

    with RemoteOpenAIServer(MODEL_NAME, server_args) as remote_server:
        # The request outlives the drain, so the client must not give up first.
        client = remote_server.get_async_client(timeout=60)
        proc = remote_server.proc
        child_pids = _get_child_pids(proc.pid)

        # Warm up, so the long request below is running by the time we check.
        await client.completions.create(model=MODEL_NAME, prompt="Hello", max_tokens=5)

        # Long enough to still be running when the drain deadline passes.
        request = asyncio.create_task(
            client.completions.create(
                model=MODEL_NAME,
                prompt="Write a story: ",
                max_tokens=8000,
                extra_body={"ignore_eos": True},
            )
        )
        await _wait_for_running_request(remote_server.url_for("metrics"))

        start_time = time.time()
        proc.send_signal(signal.SIGTERM)

        response = await asyncio.wait_for(
            request, timeout=wait_timeout + _SHUTDOWN_DETECTION_TIMEOUT
        )
        assert response.choices[0].finish_reason == "abort", (
            f"Expected the request to be aborted at the drain deadline, got "
            f"finish_reason={response.choices[0].finish_reason!r}"
        )

        # The drain timeout plus EngineCore teardown, with room for slow CI.
        max_wait = wait_timeout + 15
        while proc.poll() is None and time.time() - start_time < max_wait:
            await asyncio.sleep(0.1)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
            pytest.fail(f"Process did not exit within {max_wait}s after SIGTERM")

        assert proc.returncode in (0, -15, None), f"Unexpected: {proc.returncode}"

        await _assert_children_cleaned_up(child_pids)


@pytest.mark.asyncio
async def test_abort_timeout_fails_inflight_requests():
    """Verify abort timeout (0) immediately aborts in-flight requests."""
    server_args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "256",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.05",
        "--max-num-seqs",
        "4",
        "--shutdown-timeout",
        "0",
    ]

    with RemoteOpenAIServer(MODEL_NAME, server_args) as remote_server:
        client = remote_server.get_async_client(timeout=_ABORT_CLIENT_TIMEOUT)
        proc = remote_server.proc
        child_pids = _get_child_pids(proc.pid)

        state = ShutdownState()
        sigterm_sent = asyncio.Event()

        request_task = asyncio.create_task(
            _concurrent_request_loop(client, state, sigterm_sent, concurrency=10)
        )

        deadline = time.time() + _INFLIGHT_REQUEST_START_TIMEOUT
        while state.inflight_requests == 0 and time.time() < deadline:
            await asyncio.sleep(_INFLIGHT_REQUEST_POLL_INTERVAL)
        assert state.inflight_requests > 0

        proc.send_signal(signal.SIGTERM)
        sigterm_sent.set()

        try:
            await asyncio.wait_for(request_task, timeout=5)
        except TimeoutError:
            pass
        finally:
            state.stop_requesting = True
            if not request_task.done():
                request_task.cancel()
            await asyncio.gather(request_task, return_exceptions=True)

        # With abort timeout (0), requests should be aborted (finish_reason='abort')
        # or rejected (connection errors or API errors)
        assert (
            state.aborted_requests > 0
            or state.connection_errors > 0
            or state.got_500
            or state.got_503
        ), (
            f"Abort timeout should cause request aborts or failures. "
            f"aborted: {state.aborted_requests}, "
            f"503: {state.got_503}, 500: {state.got_500}, "
            f"conn_errors: {state.connection_errors}, "
            f"completed: {state.requests_after_sigterm}"
        )

        # Verify fast shutdown
        start_time = time.time()
        for _ in range(100):
            if proc.poll() is not None:
                break
            time.sleep(0.1)

        exit_time = time.time() - start_time
        assert exit_time < 10, f"Abort timeout shutdown took too long: {exit_time:.1f}s"

        await _assert_children_cleaned_up(child_pids)


@pytest.mark.asyncio
async def test_request_rejection_during_shutdown():
    """Verify new requests are rejected with error during shutdown."""
    shutdown_timeout = 30
    server_args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "256",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.05",
        "--max-num-seqs",
        "4",
        "--shutdown-timeout",
        str(shutdown_timeout),
    ]

    with RemoteOpenAIServer(MODEL_NAME, server_args) as remote_server:
        client = remote_server.get_async_client()
        proc = remote_server.proc
        child_pids = _get_child_pids(proc.pid)

        proc.send_signal(signal.SIGTERM)

        await asyncio.sleep(1.0)

        # Try to send new requests - they should be rejected
        rejected_count = 0
        for _ in range(10):
            try:
                await client.completions.create(
                    model=MODEL_NAME, prompt="Hello", max_tokens=10
                )
            except (
                openai.APIStatusError,
                openai.APIConnectionError,
                httpx.RemoteProtocolError,
            ):
                rejected_count += 1
            await asyncio.sleep(0.1)

        assert rejected_count > 0, (
            f"Expected requests to be rejected during shutdown, "
            f"but {rejected_count} were rejected out of 10"
        )

        _wait_for_server_exit(proc, shutdown_timeout)
        await _assert_children_cleaned_up(child_pids)


@pytest.mark.asyncio
async def test_request_reaching_draining_engine_is_retryable():
    """A request that the frontend accepts but that reaches an already draining
    engine fails with a 503, not a successful response that was aborted."""
    server_args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.05",
        "--max-num-seqs",
        "4",
        "--shutdown-timeout",
        "60",
    ]

    with RemoteOpenAIServer(MODEL_NAME, server_args) as remote_server:
        client = remote_server.get_async_client(timeout=60)
        engine_core = find_server_process(remote_server, "EngineCore")

        # Keeps the drain open while the new request arrives.
        inflight_request = asyncio.create_task(
            client.completions.create(
                model=MODEL_NAME,
                prompt="Write a story: ",
                max_tokens=8000,
                extra_body={"ignore_eos": True},
            )
        )
        try:
            await _wait_for_running_request(remote_server.url_for("metrics"))

            # Signal only the engine, so that the frontend still accepts requests.
            engine_core.send_signal(signal.SIGTERM)
            with pytest.raises(openai.InternalServerError) as exc_info:
                await client.completions.create(
                    model=MODEL_NAME, prompt="Hello", max_tokens=1
                )
            assert exc_info.value.status_code == 503
            assert not inflight_request.done()
        finally:
            # Disconnect, so that the server does not drain this request on exit.
            inflight_request.cancel()
            await asyncio.gather(inflight_request, return_exceptions=True)


@pytest.mark.asyncio
async def test_renderer_stays_open_during_drain():
    """Building an echo response with logprobs uses the renderer after generation
    ends, so a request in flight at SIGTERM needs it until the drain is over."""
    server_args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.05",
        "--max-num-seqs",
        "4",
        "--shutdown-timeout",
        "60",
    ]

    with RemoteOpenAIServer(MODEL_NAME, server_args) as remote_server:
        client = remote_server.get_async_client(timeout=60)
        inflight_request = asyncio.create_task(
            client.completions.create(
                model=MODEL_NAME,
                prompt="Write a story: ",
                max_tokens=4000,
                echo=True,
                logprobs=1,
                extra_body={"ignore_eos": True},
            )
        )
        await _wait_for_running_request(remote_server.url_for("metrics"))
        remote_server.proc.send_signal(signal.SIGTERM)

        response = await inflight_request
        assert response.choices[0].finish_reason == "length"


@pytest.mark.skip_rust_frontend(
    "closes its listener when shutdown starts instead of answering 503"
)
@pytest.mark.asyncio
@pytest.mark.parametrize("api_server_count", [1, 2])
async def test_new_stream_during_drain_gets_503(api_server_count):
    """A streaming request that arrives during the drain is rejected before its
    response starts, not with an error inside a 200 stream."""
    server_args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.05",
        "--max-num-seqs",
        "4",
        "--shutdown-timeout",
        "60",
        "--api-server-count",
        str(api_server_count),
    ]

    with RemoteOpenAIServer(MODEL_NAME, server_args, auto_port=True) as remote_server:
        client = remote_server.get_async_client(timeout=60)
        inflight_request = asyncio.create_task(
            client.completions.create(
                model=MODEL_NAME,
                prompt="Write a story: ",
                max_tokens=4000,
                extra_body={"ignore_eos": True},
            )
        )
        await _wait_for_running_request(remote_server.url_for("metrics"))
        remote_server.proc.send_signal(signal.SIGTERM)

        async def new_stream() -> httpx.Response:
            # A new connection each time, so that every API server gets some.
            async with httpx.AsyncClient() as http_client:
                return await http_client.post(
                    remote_server.url_for("v1", "completions"),
                    json={
                        "model": MODEL_NAME,
                        "prompt": "Hello",
                        "max_tokens": 1,
                        "stream": True,
                    },
                )

        # The signal takes a moment to reach every API server.
        await asyncio.sleep(1)
        responses = await asyncio.gather(*(new_stream() for _ in range(8)))
        assert not inflight_request.done()
        assert [r.status_code for r in responses] == [503] * 8

        completion = await inflight_request
        assert completion.choices[0].finish_reason == "length"


@pytest.mark.asyncio
async def test_multi_api_server_shutdown():
    """Verify shutdown works with multiple API servers."""
    server_args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "256",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.05",
        "--max-num-seqs",
        "4",
        "--shutdown-timeout",
        "30",
        "--api-server-count",
        "2",
    ]

    with RemoteOpenAIServer(MODEL_NAME, server_args, auto_port=True) as remote_server:
        client = remote_server.get_async_client()
        proc = remote_server.proc
        child_pids = _get_child_pids(proc.pid)

        assert len(child_pids) >= 2, (
            f"Expected at least 2 child processes, got {len(child_pids)}"
        )

        state = ShutdownState()
        sigterm_sent = asyncio.Event()

        # Start concurrent requests across both API servers
        request_task = asyncio.create_task(
            _concurrent_request_loop(client, state, sigterm_sent, concurrency=8)
        )

        try:
            # Drain can only complete requests the engine already admitted, so
            # wait for the server to report one instead of guessing with a sleep.
            admission_delay = await _wait_for_running_request(
                remote_server.url_for("metrics")
            )

            # Send SIGTERM to parent - should propagate to all children
            proc.send_signal(signal.SIGTERM)
            sigterm_sent.set()

            await asyncio.wait_for(request_task, timeout=_SHUTDOWN_DETECTION_TIMEOUT)
        except TimeoutError:
            pass
        finally:
            state.stop_requesting = True
            if not request_task.done():
                request_task.cancel()
            await asyncio.gather(request_task, return_exceptions=True)

        # The wait timeout must complete in-flight requests through the API
        # servers, exactly as in the single API server case above.
        assert state.requests_after_sigterm > 0, (
            f"Wait timeout should complete in-flight requests. "
            f"admission_delay: {admission_delay:.3f}s, "
            f"503: {state.got_503}, 500: {state.got_500}, "
            f"conn_errors: {state.connection_errors}, errors: {state.errors}"
        )
        # server must stop accepting new requests (503, 500, or connection close)
        assert state.got_503 or state.got_500 or state.connection_errors > 0, (
            f"Server should stop accepting requests. "
            f"completed: {state.requests_after_sigterm}, errors: {state.errors}"
        )

        for _ in range(300):  # up to 30 seconds
            if proc.poll() is not None:
                break
            time.sleep(0.1)

        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
            pytest.fail("Process did not exit after SIGTERM")

        await _assert_children_cleaned_up(child_pids)
