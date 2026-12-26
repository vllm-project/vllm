# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for middleware that's off by default and can be toggled through
server arguments, mainly --api-key and --enable-request-id-headers.
"""

import json
import sys
from http import HTTPStatus

import pytest
import requests

from tests.utils import RemoteOpenAIServer
from vllm.benchmarks.sweep.param_sweep import ParameterSweep, ParameterSweepItem
from vllm.benchmarks.sweep.serve import run_comb, server_error_handler
from vllm.benchmarks.sweep.serve_workload import (
    explore_comb_workloads,
    explore_combs_workloads,
    run_comb_workload,
)
from vllm.benchmarks.sweep.server import ServerProcess
from vllm.utils.network_utils import get_open_port

# The middleware does not depend on the model, so use a tiny generate model,
# which both the Python and the Rust frontends serve.
MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"


@pytest.mark.parametrize(
    "custom_cleanup,flags,enabled,config",
    [
        (True, [], False, False),
        (True, ["--no-enable-cache-reset"], False, False),
        (False, ["--no-enable-cache-reset"], False, False),
        (False, [], True, False),
        pytest.param(False, [], False, True, id="yaml-opt-out"),
    ],
)
def test_sweep_start_respects_cache_reset_policy(
    tmp_path, monkeypatch, custom_cleanup, flags, enabled, config
):
    """Sweep startup honors the operator's route policy on a real server."""
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "0")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    port = get_open_port()
    if config:
        config_path = tmp_path / "server_config.yaml"
        config_path.write_text("enable-cache-reset: false\n")
        flags = [*flags, "--config", str(config_path)]
    server = ServerProcess(
        [
            "vllm",
            "serve",
            MODEL_NAME,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            "float16",
            "--max-model-len",
            "128",
            "--enforce-eager",
            "--max-num-seqs",
            "2",
            "--kv-cache-memory-bytes",
            "16777216",
            "--api-key",
            "test",
            *flags,
        ],
        [sys.executable, "-c", "pass"] if custom_cleanup else [],
        show_stdout=True,
    )
    with (tmp_path / "server.log").open("wb") as log:
        server.start(log=log)
        try:
            server.wait_until_ready(timeout=300)
            headers = {"Authorization": "Bearer test"}
            response = requests.post(
                server.server_address + "/v1/completions",
                headers=headers,
                json={
                    "model": MODEL_NAME,
                    "prompt": [1, 2, 3],
                    "max_tokens": 1,
                    "temperature": 0,
                    "ignore_eos": True,
                },
                timeout=60,
            )
            assert response.status_code == HTTPStatus.OK, response.text
            assert response.json()["usage"]["completion_tokens"] == 1
            for path in ServerProcess.VLLM_RESET_CACHE_ENDPOINTS:
                response = requests.post(
                    server.server_address + path, headers=headers, timeout=30
                )
                assert response.status_code == (200 if enabled else 404), response.text
            if custom_cleanup or enabled:
                server.after_bench()
        finally:
            server.stop()


@pytest.fixture(scope="module")
def server(request: pytest.FixtureRequest):
    passed_params = []
    if hasattr(request, "param"):
        passed_params = request.param
    if isinstance(passed_params, str):
        passed_params = [passed_params]

    args = [
        # use half precision for speed and memory savings in CI environment
        "--dtype",
        "float16",
        "--max-model-len",
        "512",
        "--enforce-eager",
        "--max-num-seqs",
        "2",
        *passed_params,
    ]

    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.mark.asyncio
async def test_no_api_token(server: RemoteOpenAIServer):
    response = requests.get(server.url_for("v1/models"))
    assert response.status_code == HTTPStatus.OK


@pytest.mark.parametrize(
    "server,enabled",
    [
        (["--api-key", "test"], False),
        (["--enable-cache-reset", "--api-key", "test"], True),
    ],
    indirect=["server"],
)
def test_cache_reset_without_developer_mode(
    server: RemoteOpenAIServer, enabled, monkeypatch, tmp_path
):
    headers = {"Authorization": "Bearer test"}
    if not enabled:
        for path in ("reset_prefix_cache", "reset_mm_cache", "reset_encoder_cache"):
            for authorization in ({}, {"Authorization": "Bearer wrong"}, headers):
                response = requests.post(server.url_for(path), headers=authorization)
                assert response.status_code == HTTPStatus.NOT_FOUND
        assert (
            requests.get(server.url_for("v1/models"), headers=headers).status_code
            == 200
        )
        return
    for path in ("reset_prefix_cache", "reset_mm_cache", "reset_encoder_cache"):
        assert (
            requests.post(server.url_for(path)).status_code == HTTPStatus.UNAUTHORIZED
        )
        response = requests.post(server.url_for(path), headers=headers)
        assert response.status_code == HTTPStatus.OK
        if path == "reset_prefix_cache":
            assert isinstance(response.json()["success"], bool)
    response = requests.post(
        server.url_for("reset_prefix_cache"),
        params={"reset_running_requests": "true", "reset_external": "true"},
        headers=headers,
    )
    assert response.status_code == HTTPStatus.OK
    assert response.json() == {"success": True}
    assert (
        requests.post(server.url_for("collective_rpc"), headers=headers).status_code
        == 404
    )
    assert requests.post(server.url_for("sleep"), headers=headers).status_code == 404
    assert requests.get(server.url_for("v1/models"), headers=headers).status_code == 200

    # A Rust-delegated command may contain options absent from the Python CLI.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("VLLM_USE_RUST_BENCH", "1")
    netrc = tmp_path / "netrc"
    netrc.write_text(
        "machine 127.0.0.1 login netrc password wrong\n"
        "machine localhost login netrc password wrong\n"
    )
    netrc.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc))
    responses = []

    def record_reset(response, **kwargs):
        responses.append((response.status_code, response.request.url))

    with requests.Session() as session:
        session.hooks["response"].append(record_reset)
        sweep_server = ServerProcess(
            [
                "vllm",
                "serve",
                MODEL_NAME,
                "--host",
                server.host or "127.0.0.1",
                "--port",
                str(server.port),
            ],
            [],
            show_stdout=True,
            session=session,
        )
        for base_url in (server.url_root, f"http://localhost:{server.port}"):
            assert (
                requests.get(
                    base_url + "/v1/models",
                    headers=headers,
                    auth=lambda request: request,
                ).status_code
                == 200
            )
            sweep_server.after_bench(
                [
                    "vllm",
                    "bench",
                    "serve",
                    "--multi-turn",
                    "--base-url",
                    base_url,
                    "--header",
                    "Authorization=Bearer test",
                ]
            )
    assert (
        responses
        == [
            (HTTPStatus.OK, server.url_for(path))
            for path in ("reset_prefix_cache", "reset_mm_cache", "reset_encoder_cache")
        ]
        * 2
    )


@pytest.fixture(scope="module")
def sweep_server():
    with RemoteOpenAIServer(
        MODEL_NAME,
        [
            "--dtype",
            "float16",
            "--max-model-len",
            "128",
            "--enforce-eager",
            "--max-num-seqs",
            "2",
            "--kv-cache-memory-bytes",
            "16777216",
            "--enable-cache-reset",
            "--api-key",
            "test",
        ],
    ) as remote_server:
        yield remote_server


@pytest.fixture
def sweep_bench_command(sweep_server, tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_USE_RUST_BENCH", "0")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    dataset = tmp_path / "prompts.jsonl"
    dataset.write_text('{"prompt": "query: hello"}\n')
    return [
        "vllm",
        "bench",
        "serve",
        "--model",
        MODEL_NAME,
        "--backend",
        "openai",
        "--endpoint",
        "/v1/completions",
        "--base-url",
        sweep_server.url_root,
        "--dataset-name",
        "custom",
        "--dataset-path",
        str(dataset),
        "--custom-output-len",
        "1",
        "--temperature",
        "0",
        "--skip-tokenizer-init",
        "--skip-chat-template",
        "--num-prompts",
        "1",
        "--ready-check-timeout-sec",
        "0",
        "--hea",
        "Authorization=Bearer test",
    ]


def test_sweep_retries_failed_cleanup_results(
    sweep_server, sweep_bench_command, tmp_path
):
    """Resume must rerun real inference whose cleanup failed, then publish it."""
    server = sweep_server
    bench_cmd = sweep_bench_command
    server_cmd = ["vllm", "serve", MODEL_NAME, "--port", str(server.port)]
    kwargs = dict(
        serve_comb=ParameterSweepItem(),
        bench_comb=ParameterSweepItem(),
        link_vars=[],
        base_path=tmp_path / "results",
        num_runs=2,
        dry_run=False,
        continue_on_error=True,
    )
    failing = ServerProcess(
        server_cmd, [sys.executable, "-c", "raise SystemExit(1)"], show_stdout=True
    )
    assert run_comb(failing, bench_cmd, **kwargs) == []
    for number in range(2):
        assert not (tmp_path / "results" / f"run={number}.json").exists()
        failure = json.loads(
            (tmp_path / "results" / f"run={number}.failure.json").read_text()
        )
        assert "raise SystemExit(1)" in failure["error"]

    recovered = ServerProcess(server_cmd, [], show_stdout=True)
    empty_kwargs = {**kwargs, "base_path": tmp_path / "empty", "num_runs": 1}
    assert (
        run_comb(
            recovered, [*bench_cmd, "--model", "missing-sweep-model"], **empty_kwargs
        )
        == []
    )
    empty_path = tmp_path / "empty" / "run=0.json"
    assert not empty_path.exists()
    empty_failure = json.loads(empty_path.with_name("run=0.failure.json").read_text())
    assert empty_failure["error_type"] == "ValueError"
    assert "Invalid benchmark metrics" in empty_failure["error"]
    repaired_empty = run_comb(recovered, bench_cmd, **empty_kwargs)
    assert repaired_empty and repaired_empty[0]["completed"] == 1
    empty_path.write_text(json.dumps({**repaired_empty[0], "completed": 0}))
    repaired_empty = run_comb(recovered, bench_cmd, **empty_kwargs)
    assert repaired_empty and repaired_empty[0]["completed"] == 1
    assert json.loads(empty_path.read_text()) == repaired_empty[0]
    assert not empty_path.with_name("run=0.failure.json").exists()
    results = run_comb(recovered, bench_cmd, **kwargs)
    assert [run["run_number"] for run in results] == [0, 1]
    for number, result in enumerate(results):
        assert result["completed"] == 1
        assert (
            json.loads((tmp_path / "results" / f"run={number}.json").read_text())
            == result
        )
        assert not (tmp_path / "results" / f"run={number}.failure.json").exists()

    partial = tmp_path / "partial"
    partial_rows: list[dict[str, object]] = []
    reset_calls = []

    def lose_later_reset_responses(response, **_):
        reset_calls.append(response.request.path_url)
        if len(reset_calls) > 3:
            response.close()
            raise requests.ConnectionError("simulated reset response failure")

    partial_kwargs = {**kwargs, "base_path": partial, "num_runs": 3}
    with requests.Session() as session:
        session.hooks["response"].append(lose_later_reset_responses)
        interrupted = ServerProcess(server_cmd, [], show_stdout=True, session=session)
        with server_error_handler(
            serve_comb=ParameterSweepItem(),
            experiment_dir=partial,
            continue_on_error=True,
            all_data=partial_rows,
        ):
            partial_rows.extend(run_comb(interrupted, bench_cmd, **partial_kwargs))
    assert [row["run_number"] for row in partial_rows] == [0]
    assert partial_rows[0]["completed"] == 1
    assert json.loads((partial / "summary.json").read_text()) == partial_rows
    assert (
        reset_calls
        == ServerProcess.VLLM_RESET_CACHE_ENDPOINTS + ["/reset_prefix_cache"] * 2
    )
    assert (partial / "run=1.failure.json").exists()
    assert not (partial / "run=1.json").exists()
    assert not (partial / "run=2.json").exists()
    assert not (partial / "run=2.failure.json").exists()
    resumed = run_comb(recovered, bench_cmd, **partial_kwargs)
    assert [row["run_number"] for row in resumed] == [0, 1, 2]
    assert resumed[0] == partial_rows[0]
    assert all(row["completed"] == 1 for row in resumed)
    assert not (partial / "run=1.failure.json").exists()

    cached = tmp_path / "cached"
    cached_kwargs = {**kwargs, "base_path": cached}
    prefix_calls = 0
    fail_all = False

    def lose_prefix_reset(response, **_):
        nonlocal prefix_calls
        if response.request.path_url == "/reset_prefix_cache":
            prefix_calls += 1
            if prefix_calls == 1 or fail_all:
                response.close()
                raise requests.ConnectionError("simulated reset response failure")

    cached_rows: list[dict[str, object]] = []
    with requests.Session() as session:
        session.hooks["response"].append(lose_prefix_reset)
        interrupted = ServerProcess(server_cmd, [], show_stdout=True, session=session)
        saved = run_comb(interrupted, bench_cmd, **cached_kwargs)
        assert [row["run_number"] for row in saved] == [1]
        assert saved[0]["completed"] == 1
        fail_all = True
        with server_error_handler(
            serve_comb=ParameterSweepItem(),
            experiment_dir=cached,
            continue_on_error=True,
            all_data=cached_rows,
        ):
            cached_rows.extend(run_comb(interrupted, bench_cmd, **cached_kwargs))
    assert cached_rows == saved
    assert json.loads((cached / "summary.json").read_text()) == saved
    assert (cached / "run=0.failure.json").exists()
    assert not (cached / "run=0.json").exists()
    assert not (cached / "run=1.failure.json").exists()
    resumed = run_comb(recovered, bench_cmd, **cached_kwargs)
    assert [row["run_number"] for row in resumed] == [0, 1]
    assert all(row["completed"] == 1 for row in resumed)
    assert resumed[1] == saved[0]
    assert not (cached / "run=0.failure.json").exists()

    workload_dir = tmp_path / "workloads"
    workload_bench = ParameterSweepItem({"num_prompts": 2})
    workload_rows: list[dict[str, object]] = []
    for level in (1, 2):
        workload_rows.extend(
            run_comb_workload(
                recovered,
                bench_cmd,
                serve_comb=ParameterSweepItem(),
                bench_comb=workload_bench | {"max_concurrency": level},
                link_vars=[],
                experiment_dir=workload_dir,
                num_runs=1,
                dry_run=False,
                warmup_num_prompts=0,
                continue_on_error=False,
                workload_var="max_concurrency",
                workload_value=level,
            )
        )
    endpoint = next(workload_dir.rglob("*WL--max_concurrency=1/run=0.json"))
    invalid_endpoint = json.loads(endpoint.read_text())
    del invalid_endpoint["request_throughput"]
    endpoint.write_text(json.dumps(invalid_endpoint))
    repaired = run_comb_workload(
        recovered,
        bench_cmd,
        serve_comb=ParameterSweepItem(),
        bench_comb=workload_bench | {"max_concurrency": 1},
        link_vars=[],
        experiment_dir=workload_dir,
        num_runs=1,
        dry_run=False,
        warmup_num_prompts=0,
        continue_on_error=False,
        workload_var="max_concurrency",
        workload_value=1,
    )
    assert repaired is not None
    assert repaired[0]["completed"] == 2
    throughput = repaired[0]["request_throughput"]
    assert isinstance(throughput, (int, float))
    assert throughput > 0
    assert json.loads(endpoint.read_text()) == repaired[0]
    failed_endpoint = dict(repaired[0])
    failed_endpoint.update(completed=0, request_throughput=0, mean_e2el_ms=0)
    endpoint.write_text(json.dumps(failed_endpoint))
    repaired = run_comb_workload(
        recovered,
        bench_cmd,
        serve_comb=ParameterSweepItem(),
        bench_comb=workload_bench | {"max_concurrency": 1},
        link_vars=[],
        experiment_dir=workload_dir,
        num_runs=1,
        dry_run=False,
        warmup_num_prompts=0,
        continue_on_error=False,
        workload_var="max_concurrency",
        workload_value=1,
    )
    assert repaired and repaired[0]["completed"] == 2
    throughput = repaired[0]["request_throughput"]
    assert isinstance(throughput, (int, float))
    assert throughput > 0
    assert json.loads(endpoint.read_text()) == repaired[0]
    workload_rows[0] = repaired[0]
    offline_rows = explore_combs_workloads(
        serve_cmd=[str(tmp_path / "unavailable-server")],
        bench_cmd=bench_cmd,
        after_bench_cmd=[],
        show_stdout=True,
        server_ready_timeout=1,
        serve_params=ParameterSweep([ParameterSweepItem()]),
        bench_params=ParameterSweep([workload_bench]),
        link_vars=[],
        workload_var="max_concurrency",
        workload_iters=2,
        experiment_dir=workload_dir,
        num_runs=1,
        dry_run=False,
        warmup_num_prompts=0,
        continue_on_error=False,
    )
    assert offline_rows.to_dict("records") == workload_rows
    for row in workload_rows:
        completed = row["completed"]
        assert isinstance(completed, int)
        assert completed > 0


def test_workload_preserves_successful_real_endpoint(
    sweep_server, sweep_bench_command, tmp_path
):
    """Keep cached serial measurements when all live batch requests fail."""
    server = ServerProcess(
        ["vllm", "serve", MODEL_NAME, "--port", str(sweep_server.port)],
        [],
        show_stdout=True,
    )
    bench_comb = ParameterSweepItem({"num_prompts": 2})
    workload_dir = tmp_path / "workloads"
    workload_args = dict(
        serve_comb=ParameterSweepItem(),
        link_vars=[],
        workload_var="max_concurrency",
        experiment_dir=workload_dir,
        num_runs=1,
        dry_run=False,
        warmup_num_prompts=0,
        continue_on_error=True,
    )
    serial = run_comb_workload(
        server,
        sweep_bench_command,
        bench_comb=bench_comb | {"max_concurrency": 1},
        workload_value=1,
        **workload_args,
    )
    assert serial and serial[0]["completed"] == 2

    partial_rows = explore_comb_workloads(
        server,
        [*sweep_bench_command, "--model", "missing-sweep-model"],
        bench_comb=bench_comb,
        workload_iters=4,
        **workload_args,
    )
    assert partial_rows == serial
    (failure,) = workload_dir.rglob("run=0.failure.json")
    assert "WL--max_concurrency=2" in failure.parent.name
    assert "Invalid benchmark metrics" in json.loads(failure.read_text())["error"]


@pytest.mark.asyncio
async def test_no_request_id_header(server: RemoteOpenAIServer):
    response = requests.get(server.url_for("health"))
    assert "X-Request-Id" not in response.headers


@pytest.mark.parametrize(
    "server",
    [["--api-key", "test"]],
    indirect=True,
)
@pytest.mark.asyncio
async def test_missing_api_token(server: RemoteOpenAIServer):
    response = requests.get(server.url_for("v1/models"))
    assert response.status_code == HTTPStatus.UNAUTHORIZED


@pytest.mark.parametrize(
    "server",
    [["--api-key", "test"]],
    indirect=True,
)
@pytest.mark.asyncio
async def test_passed_api_token(server: RemoteOpenAIServer):
    response = requests.get(
        server.url_for("v1/models"), headers={"Authorization": "Bearer test"}
    )
    assert response.status_code == HTTPStatus.OK


@pytest.mark.parametrize(
    "server",
    [["--api-key", "test"]],
    indirect=True,
)
@pytest.mark.asyncio
async def test_not_v1_or_v2_path_skips_auth(server: RemoteOpenAIServer):
    # Authorization check is skipped for paths that
    # don't start with /v1 or /v2 (e.g. /health, /metrics).
    response = requests.get(server.url_for("health"))
    assert response.status_code == HTTPStatus.OK


# ---------------------------------------------------------------------------
# /v2 path authentication tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "server",
    [["--api-key", "test"]],
    indirect=True,
)
@pytest.mark.asyncio
async def test_v2_endpoint_rejects_missing_api_token(server: RemoteOpenAIServer):
    # /v2 paths require authentication when --api-key is set.
    body = {
        "model": MODEL_NAME,
        "texts": ["hello"],
        "embedding_types": ["float"],
    }
    response = requests.post(server.url_for("/v2/embed"), json=body)
    assert response.status_code == HTTPStatus.UNAUTHORIZED


@pytest.mark.parametrize(
    "server",
    [["--api-key", "test"]],
    indirect=True,
)
@pytest.mark.asyncio
async def test_v2_endpoint_accepts_valid_api_token(server: RemoteOpenAIServer):
    # A valid API key passes authentication; a generate model serves no
    # /v2/embed route, so the request fails after it.
    body = {
        "model": MODEL_NAME,
        "texts": ["hello"],
        "embedding_types": ["float"],
    }
    response = requests.post(
        server.url_for("/v2/embed"),
        json=body,
        headers={"Authorization": "Bearer test"},
    )
    assert response.status_code != HTTPStatus.UNAUTHORIZED


@pytest.mark.parametrize(
    "server",
    ["--enable-request-id-headers"],
    indirect=True,
)
@pytest.mark.asyncio
async def test_enable_request_id_header(server: RemoteOpenAIServer):
    response = requests.get(server.url_for("health"))
    assert "X-Request-Id" in response.headers
    assert len(response.headers.get("X-Request-Id", "")) == 32


@pytest.mark.parametrize(
    "server",
    ["--enable-request-id-headers"],
    indirect=True,
)
@pytest.mark.asyncio
async def test_custom_request_id_header(server: RemoteOpenAIServer):
    response = requests.get(
        server.url_for("health"), headers={"X-Request-Id": "Custom"}
    )
    assert "X-Request-Id" in response.headers
    assert response.headers.get("X-Request-Id") == "Custom"
