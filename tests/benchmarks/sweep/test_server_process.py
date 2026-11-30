# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import contextlib
import json
import os
import signal
import socket
import sys

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.benchmarks.sweep.param_sweep import ParameterSweep, ParameterSweepItem
from vllm.benchmarks.sweep.serve import _comb_needs_server, run_comb
from vllm.benchmarks.sweep.server import ServerProcess

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(not hasattr(os, "fork"), reason="Requires POSIX process groups"),
]


@pytest.mark.parametrize(
    "bench_url,server_url,forward",
    [
        ("http://localhost:8000", "http://127.0.0.1:8000", True),
        ("http://127.0.0.1:8000", "http://localhost:8000", True),
        ("http://localhost:8000", "http://[::1]:8000", True),
        ("http://[::1]:8000", "http://localhost:8000", True),
        ("http://127.0.0.1:8000", "http://[::1]:8000", False),
        ("http://127.0.0.2:8000", "http://127.0.0.1:8000", False),
        ("http://localhost:8001", "http://127.0.0.1:8000", False),
        ("https://localhost:8000", "http://127.0.0.1:8000", False),
        ("http://other.example:8000", "http://127.0.0.1:8000", False),
        ("http://localhost.example:8000", "http://127.0.0.1:8000", False),
    ],
)
def test_reset_authorization_only_accepts_localhost_aliases(
    bench_url, server_url, forward
):
    authorization = ServerProcess._get_reset_authorization(
        [
            "vllm",
            "bench",
            "serve",
            "--base-url",
            bench_url,
            "--header",
            "Authorization=Bearer test",
        ],
        server_url,
    )
    assert authorization == ("Bearer test" if forward else None)


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("endpoint", ServerProcess.VLLM_RESET_CACHE_ENDPOINTS)
def test_cache_resets_reject_redirects(monkeypatch, status, endpoint):
    """A successful redirect destination does not prove the reset POST succeeded."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = []

    async def reset(request):
        calls.append((request.method, request.path))
        if request.path == endpoint:
            return web.Response(status=status, headers={"Location": "/redirected"})
        return web.json_response({"success": True})

    async def redirected(request):
        calls.append((request.method, request.path))
        return web.json_response({"success": True})

    async def run():
        app = web.Application()
        for path in ServerProcess.VLLM_RESET_CACHE_ENDPOINTS:
            app.router.add_post(path, reset)
        app.router.add_route("*", "/redirected", redirected)
        async with TestServer(app) as target:
            server = ServerProcess(
                ["vllm", "serve", "stub", "--port", str(target.port)],
                [],
                show_stdout=True,
            )
            await asyncio.to_thread(server.after_bench)

    with pytest.raises(RuntimeError, match=f"HTTP {status}"):
        asyncio.run(run())
    assert calls == [
        ("POST", path)
        for path in ServerProcess.VLLM_RESET_CACHE_ENDPOINTS[
            : ServerProcess.VLLM_RESET_CACHE_ENDPOINTS.index(endpoint) + 1
        ]
    ]


@pytest.mark.parametrize("rust_bench", [False, True])
@pytest.mark.parametrize(
    "reset_body,status,succeeds",
    [
        ('{"success": true}', 200, True),
        ('{"success": false}', 200, False),
        ("{}", 200, False),
        ("null", 200, False),
        ('{"success": "true"}', 200, False),
        ("not json", 200, False),
        ('{"success": true}', 300, False),
    ],
)
def test_benchmark_reset_preserves_effective_authorization(
    monkeypatch, reset_body, status, succeeds, rust_bench
):
    """Reset credentials must follow each backend's repeated-header semantics."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("VLLM_USE_RUST_BENCH", str(int(rust_bench)))
    if not rust_bench:
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    authorization = "Bearer cli=key" if rust_bench else "Bearer env-key"
    reset_calls = []

    async def reset(request):
        if request.headers.get("Authorization") != authorization:
            return web.Response(status=401)
        reset_calls.append(request.path)
        if request.path == "/reset_prefix_cache":
            return web.Response(
                status=status, text=reset_body, content_type="application/json"
            )
        return web.Response()

    async def run():
        app = web.Application()
        for endpoint in ServerProcess.VLLM_RESET_CACHE_ENDPOINTS:
            app.router.add_post(endpoint, reset)
        async with TestServer(app) as target:
            server = ServerProcess(
                ["vllm", "serve", "stub", "--port", str(target.port)],
                [],
                show_stdout=True,
            )
            await asyncio.to_thread(
                server.after_bench,
                [
                    "vllm",
                    "bench",
                    "serve",
                    *(["--multi-turn"] if rust_bench else []),
                    "--backend",
                    "openai-chat",
                    "--model",
                    "stub",
                    "--base-url",
                    str(target.make_url("")).rstrip("/"),
                    "--header",
                    "authorization=Bearer cli=key",
                    "--header",
                    "X-Trace=trace",
                ],
            )

    if succeeds:
        asyncio.run(run())
        assert reset_calls == ServerProcess.VLLM_RESET_CACHE_ENDPOINTS
    else:
        with pytest.raises((RuntimeError, ValueError)):
            asyncio.run(run())
        assert reset_calls == ["/reset_prefix_cache"]


@pytest.mark.parametrize("stop_kwargs", [{}, {"grace_period": 1.0}])
@pytest.mark.parametrize("parent_exits", [False, True])
def test_stop_cleans_up_server_process_group(parent_exits: bool, stop_kwargs):
    """Sweep cleanup must terminate workers even if the server already exited."""
    script = """
import os
import signal
import socket
import sys

with socket.create_connection(("127.0.0.1", int(sys.argv[1]))) as connection:
    if os.fork() == 0:
        # A graceful stop should signal the parent and allow it to drain workers.
        signal.signal(signal.SIGTERM, lambda *_: connection.sendall(b"T"))
        connection.sendall(b"R")
        connection.recv(1)
    elif sys.argv[2] == "True":
        os._exit(1)
    else:
        signal.pause()
"""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(10)
        server = ServerProcess(
            [
                sys.executable,
                "-c",
                script,
                str(listener.getsockname()[1]),
                str(parent_exits),
            ],
            [],
            show_stdout=True,
        )
        assert server.stop() is False
        try:
            with server:
                process = server._server_process
                connection, _ = listener.accept()
                with contextlib.closing(connection):
                    connection.settimeout(10)
                    assert connection.recv(1) == b"R"
                    if parent_exits:
                        assert process.wait(timeout=10) == 1
                    forced = server.stop(**stop_kwargs)
                    assert forced is ("grace_period" not in stop_kwargs)
                    assert server.stop() is False
                    assert connection.recv(1) == b"", "Server worker is still alive"
                    assert process.returncode is not None, "Server was not reaped"
        finally:
            # Keep failing regressions from leaking the deliberately orphaned worker.
            if server._server_process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(server._server_process.pid, signal.SIGKILL)
                server._server_process.wait(timeout=10)


@pytest.mark.parametrize(
    "env_key,benchmark_fails,cross_origin,reset_succeeds,continue_on_error,bench_host",
    [
        (None, False, False, True, False, "127.0.0.1"),
        (None, False, False, True, False, "localhost"),
        ("env-key", False, False, True, False, "127.0.0.1"),
        (None, True, False, True, True, "127.0.0.1"),
        ("env-key", False, True, True, False, "127.0.0.1"),
        (None, False, False, False, False, "127.0.0.1"),
        (None, False, False, False, True, "127.0.0.1"),
    ],
)
def test_sweep_reset_uses_benchmark_authorization(
    tmp_path,
    monkeypatch,
    env_key,
    benchmark_fails,
    cross_origin,
    reset_succeeds,
    continue_on_error,
    bench_host,
):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("VLLM_USE_RUST_BENCH", "0")
    if env_key is not None:
        monkeypatch.setenv("OPENAI_API_KEY", env_key)

    dataset = tmp_path / "prompts.jsonl"
    if not benchmark_fails:
        dataset.write_text('{"prompt":"hello"}\n')

    reset_calls = []
    explicit = "Bearer cli=key"
    inference_calls = []
    reset_authorization = f"Bearer {env_key}" if cross_origin else explicit

    async def reset(request):
        reset_calls.append(request.path)
        if request.headers.getall("Authorization", []) != [reset_authorization]:
            return web.Response(status=401)
        if request.path == "/reset_prefix_cache":
            return web.json_response({"success": reset_succeeds})
        return web.Response()

    async def completions(request):
        if request.headers.getall("Authorization", []) != [explicit]:
            return web.Response(status=401)
        inference_calls.append(request.path)
        return web.Response(
            content_type="text/event-stream",
            text=(
                'data: {"choices":[{"text":"hello"}]}\n\n'
                'data: {"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    async def sweep():
        app = web.Application()
        app.router.add_post("/v1/completions", completions)
        for path in ServerProcess.VLLM_RESET_CACHE_ENDPOINTS:
            app.router.add_post(path, reset)

        async with contextlib.AsyncExitStack() as stack:
            managed = await stack.enter_async_context(TestServer(app))
            if cross_origin:
                bench_app = web.Application()
                bench_app.router.add_post("/v1/completions", completions)
                target = await stack.enter_async_context(TestServer(bench_app))
                destination = [f"--base_url={str(target.make_url('')).rstrip('/')}"]
            else:
                destination = ["--host", bench_host, "--port", str(managed.port)]

            server = ServerProcess(
                ["vllm", "--port", str(managed.port)], [], show_stdout=True
            )
            bench_cmd = [
                "vllm",
                "bench",
                "serve",
                *destination,
                "--model",
                "stub",
                "--dataset-name",
                "custom",
                "--dataset-path",
                str(dataset),
                "--skip-tokenizer-init",
                "--skip-chat-template",
                "--num-prompts",
                "1",
                "--ready-check-timeout-sec",
                "0",
                "--header",
                "Authorization=Bearer replaced",
            ]
            return await asyncio.to_thread(
                run_comb,
                server,
                bench_cmd,
                serve_comb=ParameterSweepItem(),
                bench_comb=ParameterSweepItem({"header": f"authorization={explicit}"}),
                link_vars=[],
                base_path=tmp_path / "results",
                num_runs=1 if reset_succeeds else 2,
                dry_run=False,
                continue_on_error=continue_on_error,
            )

    if not reset_succeeds:
        with pytest.raises(RuntimeError, match="Prefix cache reset did not succeed"):
            asyncio.run(sweep())
        assert set(reset_calls) == {"/reset_prefix_cache"}
        assert not (tmp_path / "results" / "run=0.json").exists()
        assert not (tmp_path / "results" / "run=1.json").exists()
        assert len(inference_calls) == 1
        reset_succeeds = True
        resumed = asyncio.run(sweep())
        assert resumed and resumed[0]["completed"] == 1
        assert len(inference_calls) == 2, "Resume must rerun the failed measurement"
        return

    results = asyncio.run(sweep())
    assert reset_calls == ServerProcess.VLLM_RESET_CACHE_ENDPOINTS
    if benchmark_fails:
        assert results == []
        assert (tmp_path / "results" / "run=0.failure.json").exists()
    else:
        assert results and results[0]["completed"] == 1


def test_custom_cleanup_failure_keeps_later_runs_retryable(tmp_path):
    """Custom hooks retain per-run --continue-on-error behavior and safe resume."""
    script = tmp_path / "commands.py"
    events = tmp_path / "events.jsonl"
    script.write_text("""
import argparse
import json
import sys
from pathlib import Path

mode, event_path = sys.argv[1:3]
events = Path(event_path)
previous = events.read_text().splitlines() if events.exists() else []
with events.open("a") as f:
    f.write(json.dumps(mode) + "\\n")
if mode == "cleanup":
    sys.exit(sum(json.loads(line) == "cleanup" for line in previous) < 2)
parser = argparse.ArgumentParser()
parser.add_argument("--result-dir")
parser.add_argument("--result-filename")
args, _ = parser.parse_known_args(sys.argv[3:])
result = Path(args.result_dir) / args.result_filename
result.write_text('{"completed": 1}')
result.with_suffix(".timeline.html").write_text("timeline")
""")
    bench_cmd = [sys.executable, str(script), "benchmark", str(events)]
    server = ServerProcess(
        ["external-server"],
        [sys.executable, str(script), "cleanup", str(events)],
        show_stdout=True,
    )
    kwargs = dict(
        serve_comb=ParameterSweepItem(),
        bench_comb=ParameterSweepItem(),
        link_vars=[],
        base_path=tmp_path / "results",
        num_runs=3,
        dry_run=False,
        continue_on_error=True,
    )
    results = run_comb(server, bench_cmd, **kwargs)
    assert [run["run_number"] for run in results] == [1, 2]
    assert not (tmp_path / "results" / "run=0.json").exists()
    assert not (tmp_path / "results" / "run=0.timeline.html").exists()
    assert (tmp_path / "results" / "run=0.failure.json").exists()
    assert (tmp_path / "results" / "run=1.timeline.html").read_text() == "timeline"
    assert _comb_needs_server(
        ParameterSweepItem(),
        ParameterSweep([ParameterSweepItem()]),
        tmp_path / "results",
    )
    assert [json.loads(line) for line in events.read_text().splitlines()] == [
        "benchmark",
        "cleanup",
        "cleanup",
        "benchmark",
        "cleanup",
        "benchmark",
        "cleanup",
    ]
    # Older sweep versions could leave a result alongside the failure marker.
    (tmp_path / "results" / "run=0.json").write_text('{"completed": 999}')
    resumed = run_comb(server, bench_cmd, **kwargs)
    assert [run["run_number"] for run in resumed] == [0, 1, 2]
    assert all(run["completed"] == 1 for run in resumed)
    assert not (tmp_path / "results" / "run=0.failure.json").exists()
    assert (tmp_path / "results" / "run=0.timeline.html").read_text() == "timeline"
    assert not list((tmp_path / "results").glob(".pending-*"))
    assert not _comb_needs_server(
        ParameterSweepItem(),
        ParameterSweep([ParameterSweepItem()]),
        tmp_path / "results",
    )
    assert (
        sum(json.loads(line) == "benchmark" for line in events.read_text().splitlines())
        == 4
    )
