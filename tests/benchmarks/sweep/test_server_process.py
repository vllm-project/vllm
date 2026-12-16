# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import pandas as pd
import pybase64 as base64
import pytest
import requests
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.benchmarks.sweep.param_sweep import ParameterSweep, ParameterSweepItem
from vllm.benchmarks.sweep.serve import (
    _comb_needs_server,
    _get_comb_base_path,
    run_comb,
    run_combs,
)
from vllm.benchmarks.sweep.serve_workload import explore_combs_workloads
from vllm.benchmarks.sweep.server import ServerProcess
from vllm.utils.network_utils import get_open_ports_list

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(not hasattr(os, "fork"), reason="Requires POSIX process groups"),
]


@pytest.mark.parametrize("custom_cleanup", [False, True])
@pytest.mark.parametrize(
    "flags,config,enabled",
    [
        ([], None, None),
        (["--enable-cache-reset"], None, True),
        (["--no-enable-cache-reset"], None, False),
        (["--disable-cache-reset"], None, False),
        (["--no_enable_cache_reset"], None, False),
        (["--enable-cache-reset", "--disable-cache-reset"], None, False),
        ([], "enable-cache-reset: false", False),
        ([], "enable-cache-reset: true", True),
        (["--enable-cache-reset"], "enable-cache-reset: false", True),
        (["--no-enable-cache-reset"], "enable-cache-reset: true", False),
        ([], "{}", None),
    ],
)
def test_server_start_preserves_cache_reset_setting(
    tmp_path, custom_cleanup, flags, config, enabled
):
    """Automatic reset enablement must preserve the operator's route policy."""
    script = tmp_path / "vllm"
    result = tmp_path / "args.json"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"Path({str(result)!r}).write_text(json.dumps(sys.argv[1:]))\n"
    )
    script.chmod(0o755)
    command = [str(script), "serve", "model", *flags]
    if config is not None:
        config_path = tmp_path / "server_config.yaml"
        config_path.write_text(config)
        command.extend(["--config", str(config_path)])
    server = ServerProcess(
        command, ["custom-cleanup"] if custom_cleanup else [], show_stdout=True
    )
    with server:
        assert server._server_process.wait(timeout=10) == 0
    launched = json.loads(result.read_text())
    from argparse import BooleanOptionalAction

    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser()
    parser.add_argument("command", nargs="*")
    parser.add_argument("--enable-cache-reset", action=BooleanOptionalAction)
    args = parser.parse_args(launched)
    expected = enabled if enabled is not None else (None if custom_cleanup else True)
    assert args.enable_cache_reset is expected
    if custom_cleanup or flags or enabled is not None:
        assert launched == command[1:]
    assert server.server_cmd == command


@pytest.mark.parametrize("use_session", [False, True])
@pytest.mark.parametrize("credential", ["explicit", "environment", "none"])
def test_reset_authorization_overrides_netrc(
    tmp_path, monkeypatch, use_session, credential
):
    """Selected reset credentials outrank netrc and an injected session's auth."""
    netrc = tmp_path / "netrc"
    netrc.write_text("machine 127.0.0.1 login netrc password secret\n")
    netrc.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    if credential != "none":
        monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    if credential == "none":
        user = "session" if use_session else "netrc"
        expected = "Basic " + base64.b64encode(f"{user}:secret".encode()).decode()
    else:
        expected = "Bearer " + (
            "explicit-key" if credential == "explicit" else "environment-key"
        )
    calls = []

    async def reset(request):
        calls.append((request.path, request.headers.getall("Authorization", [])))
        if request.headers.getall("Authorization", []) != [expected]:
            return web.Response(status=401)
        return web.json_response({"success": True})

    async def run(session):
        app = web.Application()
        for endpoint in ServerProcess.VLLM_RESET_CACHE_ENDPOINTS:
            app.router.add_post(endpoint, reset)
        async with TestServer(app) as target:
            server = ServerProcess(
                ["vllm", "--port", str(target.port)],
                [],
                show_stdout=True,
                session=session,
            )
            bench_cmd = (
                [
                    "vllm",
                    "bench",
                    "serve",
                    "--port",
                    str(target.port),
                    "--header",
                    "Authorization=Bearer explicit-key",
                ]
                if credential == "explicit"
                else None
            )
            await asyncio.to_thread(server.after_bench, bench_cmd)

    with requests.Session() as session:
        session.auth = ("session", "secret")
        asyncio.run(run(session if use_session else None))
        assert session.trust_env is True
    assert calls == [
        (path, [expected]) for path in ServerProcess.VLLM_RESET_CACHE_ENDPOINTS
    ]


@pytest.fixture
def sweep_commands(tmp_path):
    script = tmp_path / "vllm"
    events = tmp_path / "events.jsonl"
    script.write_text(
        f"#!{sys.executable}\n"
        """
import argparse
import json
import sys
import socket
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("mode")
parser.add_argument("--port", type=int)
parser.add_argument("--events")
parser.add_argument("--previous-port", type=int)
parser.add_argument("--fail-after", type=int, default=0)
parser.add_argument("--allow-resets")
parser.add_argument("--reset-script")
parser.add_argument("--interrupt-before")
parser.add_argument("--max-concurrency", type=int, default=1)
parser.add_argument("--reset-result", default="true")
parser.add_argument("--result-dir")
parser.add_argument("--result-filename")
parser.add_argument("--completed", type=int, default=1)
parser.add_argument("--fail-at-concurrency", type=int)
args, _ = parser.parse_known_args()
if args.mode == "serve":
    prefix_resets = 0
    def record(kind):
        with Path(args.events).open("a") as f:
            f.write(json.dumps([kind, args.reset_result]) + "\\n")
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
        def do_POST(self):
            record("inference" if self.path == "/inference" else "reset")
            global prefix_resets
            if self.path == "/reset_prefix_cache":
                prefix_resets += 1
            success = (
                args.reset_result == "true"
                or self.path != "/reset_prefix_cache"
                or prefix_resets <= args.fail_after
                or (args.allow_resets and Path(args.allow_resets).exists())
            )
            if self.path == "/reset_prefix_cache" and args.reset_script:
                sequence = Path(args.reset_script).read_text().splitlines()
                success = sequence[min(prefix_resets - 1, len(sequence) - 1)] == "true"
            body = json.dumps({"success": bool(success)}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    if args.reset_result == "true":
        with socket.socket() as previous:
            assert previous.connect_ex(("127.0.0.1", args.previous_port)) != 0
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    record("start")
    server.serve_forever()
else:
    if args.interrupt_before:
        trigger = Path(args.interrupt_before)
        if trigger.exists() and trigger.read_text() == args.result_filename:
            import os, signal
            trigger.unlink()
            os.kill(os.getppid(), signal.SIGINT)
            raise SystemExit(0)
    with urllib.request.urlopen(urllib.request.Request(
        f"http://127.0.0.1:{args.port}/inference", method="POST"
    )) as response:
        assert response.status == 200
    result = {
        "completed": (
            0 if args.max_concurrency == args.fail_at_concurrency else args.completed
        ),
        "request_throughput": args.max_concurrency,
        "mean_e2el_ms": 1000,
    }
    (Path(args.result_dir) / args.result_filename).write_text(json.dumps(result))
"""
    )
    script.chmod(0o755)
    return script, events


@pytest.mark.parametrize("workload_var", ["request_rate", "max_concurrency"])
@pytest.mark.parametrize(("failed_level", "successful_level"), [(1, 4), (4, 1)])
def test_workload_summary_preserves_successful_endpoint(
    tmp_path, sweep_commands, workload_var, failed_level, successful_level
):
    script, events = sweep_commands
    port = str(get_open_ports_list(1)[0])
    output = tmp_path / "results"
    results = explore_combs_workloads(
        serve_cmd=[
            str(script),
            "serve",
            "--port",
            port,
            "--previous-port",
            port,
            "--events",
            str(events),
        ],
        bench_cmd=[
            str(script),
            "bench",
            "--port",
            port,
            "--num-prompts",
            "4",
            "--fail-at-concurrency",
            str(failed_level),
        ],
        after_bench_cmd=[],
        show_stdout=True,
        server_ready_timeout=10,
        serve_params=ParameterSweep([ParameterSweepItem()]),
        bench_params=ParameterSweep([ParameterSweepItem()]),
        link_vars=[],
        workload_var=workload_var,
        workload_iters=4,
        experiment_dir=output,
        num_runs=1,
        dry_run=False,
        warmup_num_prompts=0,
        continue_on_error=True,
    )

    (saved,) = output.rglob("run=0.json")
    row = json.loads(saved.read_text())
    assert row[workload_var] == successful_level
    assert row["completed"] == 1
    assert results.to_dict("records") == [row]
    assert pd.read_csv(output / "summary.csv", index_col=0).to_dict("records") == [row]

    (failure,) = output.rglob("run=0.failure.json")
    assert f"WL--{workload_var}={failed_level}" in failure.parent.name
    assert json.loads(failure.read_text())["error_type"] == "ValueError"
    recorded = [json.loads(line) for line in events.read_text().splitlines()]
    assert sum(kind == "inference" for kind, _ in recorded) == 2


@pytest.mark.parametrize("continue_on_error", [False, True])
def test_workload_reset_failure_stops_only_its_server(
    tmp_path, continue_on_error, sweep_commands
):
    """A failed reset stops that listener; continuation launches the next one."""
    script, events = sweep_commands
    ports = get_open_ports_list(2)
    kwargs = dict(
        serve_cmd=[
            str(script),
            "serve",
            "--events",
            str(events),
            "--previous-port",
            str(ports[0]),
        ],
        bench_cmd=[str(script), "bench", "--num-prompts", "2"],
        after_bench_cmd=[],
        show_stdout=True,
        server_ready_timeout=10,
        serve_params=ParameterSweep.from_records(
            [
                {"_benchmark_name": "bad", "port": ports[0], "reset_result": "false"},
                {"_benchmark_name": "good", "port": ports[1], "reset_result": "true"},
            ]
        ),
        bench_params=ParameterSweep.from_records([{"port": port} for port in ports]),
        link_vars=[("port", "port")],
        workload_var="max_concurrency",
        workload_iters=2,
        experiment_dir=tmp_path / "results",
        num_runs=1,
        dry_run=False,
        warmup_num_prompts=0,
        continue_on_error=continue_on_error,
    )
    if continue_on_error:
        results = explore_combs_workloads(**kwargs)
        assert len(results) == 2
        assert set(results["reset_result"]) == {"true"}
        failure = json.loads(
            (tmp_path / "results" / "SERVE-bad-failure.json").read_text()
        )
        assert failure["error_type"] == "RuntimeError"
        assert "Prefix cache reset did not succeed" in failure["error"]
    else:
        with pytest.raises(RuntimeError, match="Prefix cache reset did not succeed"):
            explore_combs_workloads(**kwargs)
    recorded = [json.loads(line) for line in events.read_text().splitlines()]
    expected_bad = [["start", "false"], ["inference", "false"], ["reset", "false"]]
    if continue_on_error:
        expected_bad.append(["reset", "false"])
    assert [event for event in recorded if event[1] == "false"] == expected_bad
    assert [event for event in recorded if event[0] == "start"] == [
        ["start", "false"]
    ] + ([["start", "true"]] if continue_on_error else [])
    for port in ports:
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", port), timeout=1)


@pytest.mark.parametrize(
    "mode,successful_bad",
    [("serve", 1), ("serve", 3), ("workload", 1), ("workload", 3), ("workload", 5)],
)
def test_reset_failure_preserves_completed_summary_rows(
    tmp_path, sweep_commands, mode, successful_bad
):
    """Partial rows survive server shutdown and resume executes only missing runs."""
    script, events = sweep_commands
    ports = get_open_ports_list(2)
    unblock = tmp_path / "allow-resets"
    output = tmp_path / "results"
    num_runs = 4 if mode == "serve" else 2
    per_server = num_runs if mode == "serve" else num_runs * 4
    kwargs = dict(
        serve_cmd=[
            str(script),
            "serve",
            "--events",
            str(events),
            "--previous-port",
            str(ports[0]),
            "--allow-resets",
            str(unblock),
        ],
        bench_cmd=[str(script), "bench", "--num-prompts", "4"],
        after_bench_cmd=[],
        show_stdout=True,
        server_ready_timeout=10,
        serve_params=ParameterSweep.from_records(
            [
                {
                    "_benchmark_name": "bad",
                    "port": ports[0],
                    "reset_result": "false",
                    "fail_after": successful_bad,
                },
                {"_benchmark_name": "good", "port": ports[1], "reset_result": "true"},
            ]
        ),
        bench_params=ParameterSweep.from_records([{"port": port} for port in ports]),
        link_vars=[("port", "port")],
        experiment_dir=output,
        num_runs=num_runs,
        dry_run=False,
        warmup_num_prompts=0,
        continue_on_error=True,
    )
    run = run_combs if mode == "serve" else explore_combs_workloads
    if mode == "workload":
        kwargs.update(workload_var="max_concurrency", workload_iters=4)
    results = run(**kwargs)
    assert len(results[results["_benchmark_name"] == "bad"]) == successful_bad
    assert len(results[results["_benchmark_name"] == "good"]) == per_server
    assert len(pd.read_csv(output / "summary.csv")) == successful_bad + per_server
    saved = [
        row
        for folder in output.glob("SERVE--bad*")
        if (folder / "summary.json").exists()
        for row in json.loads((folder / "summary.json").read_text())
    ]
    assert len(saved) == successful_bad
    failed = list(output.rglob("run=*.failure.json"))
    assert len(failed) == 1
    assert (
        not failed[0]
        .with_name(failed[0].name.replace(".failure.json", ".json"))
        .exists()
    )
    before = [json.loads(line) for line in events.read_text().splitlines()]
    assert (
        sum(event == ["inference", "false"] for event in before) == successful_bad + 1
    )

    unblock.touch()
    resumed = run(**kwargs)
    assert len(resumed) == 2 * per_server
    keys = ["_benchmark_name", "run_number"]
    if mode == "workload":
        keys.append("max_concurrency")
    assert not resumed.duplicated(subset=keys).any()
    assert len(pd.read_csv(output / "summary.csv")) == len(resumed)
    after = [json.loads(line) for line in events.read_text().splitlines()][
        len(before) :
    ]
    assert (
        sum(event == ["inference", "false"] for event in after)
        == per_server - successful_bad
    )
    assert ["inference", "true"] not in after
    assert not list(output.rglob("*.failure.json"))


@pytest.mark.parametrize(
    "workload_var,workload_iters,warmup",
    [("max_concurrency", 2, 0), ("max_concurrency", 4, 1), ("request_rate", 4, 1)],
)
def test_cached_workload_resume_needs_no_server(
    tmp_path, sweep_commands, workload_var, workload_iters, warmup
):
    """Cached workload plans rebuild offline; missing results still need execution."""
    script, events = sweep_commands
    port = get_open_ports_list(1)[0]
    allow = tmp_path / "allow"
    allow.touch()
    output = tmp_path / "results"
    kwargs = dict(
        serve_cmd=[
            str(script),
            "serve",
            "--events",
            str(events),
            "--allow-resets",
            str(allow),
        ],
        bench_cmd=[str(script), "bench", "--num-prompts", "4"],
        after_bench_cmd=[],
        show_stdout=True,
        server_ready_timeout=10,
        serve_params=ParameterSweep.from_records(
            [{"port": port, "reset_result": "false"}]
        ),
        bench_params=ParameterSweep.from_records([{"port": port}]),
        link_vars=[("port", "port")],
        workload_var=workload_var,
        workload_iters=workload_iters,
        experiment_dir=output,
        num_runs=1,
        warmup_num_prompts=warmup,
        dry_run=False,
        continue_on_error=False,
    )
    original = explore_combs_workloads(**kwargs)
    assert len(original) == workload_iters
    offline = script.with_name("offline")
    script.rename(offline)
    before = events.read_text()
    (output / "summary.csv").unlink()
    resumed = explore_combs_workloads(**kwargs)
    pd.testing.assert_frame_equal(resumed, original, check_exact=True)
    assert len(pd.read_csv(output / "summary.csv")) == workload_iters
    assert events.read_text() == before

    result = next(
        output.rglob(
            f"*WL--{workload_var}=2/run=0.json" if workload_iters > 2 else "run=0.json"
        )
    )
    saved = result.read_text()
    for invalid in ("missing", "marked", "malformed", "warmup"):
        if invalid == "warmup" and not warmup:
            continue
        victim = result.parent / "warmup.json" if invalid == "warmup" else result
        contents = victim.read_text()
        marker = victim.with_name(victim.stem + ".failure.json")
        if invalid == "marked":
            marker.write_text("{}")
        elif invalid == "malformed":
            victim.write_text("[]")
        else:
            victim.unlink()
        with pytest.raises(FileNotFoundError):
            explore_combs_workloads(**kwargs)
        marker.unlink(missing_ok=True)
        victim.write_text(contents)
    assert result.read_text() == saved
    offline.rename(script)
    result.unlink()
    repaired = explore_combs_workloads(**kwargs)
    pd.testing.assert_frame_equal(repaired, original, check_exact=True)

    endpoint = next(output.rglob(f"*WL--{workload_var}=1/run=0.json"))
    valid_endpoint = json.loads(endpoint.read_text())
    metric = (
        "mean_e2el_ms" if workload_var == "max_concurrency" else "request_throughput"
    )
    for invalid_metric in (None, "invalid", float("nan"), float("inf"), -1, "empty"):
        invalid_endpoint = dict(valid_endpoint)
        if invalid_metric == "empty":
            invalid_endpoint.update(completed=0, request_throughput=0, mean_e2el_ms=0)
        elif invalid_metric is None:
            del invalid_endpoint["request_throughput"]
        else:
            invalid_endpoint[metric] = invalid_metric
        endpoint.write_text(json.dumps(invalid_endpoint))
        before_repair = events.read_text().splitlines()
        repaired = explore_combs_workloads(**kwargs)
        pd.testing.assert_frame_equal(repaired, original, check_exact=True)
        assert json.loads(endpoint.read_text()) == valid_endpoint
        repair_events = [
            json.loads(line)
            for line in events.read_text().splitlines()[len(before_repair) :]
        ]
        assert repair_events == (
            [["start", "false"], ["inference", "false"]] + [["reset", "false"]] * 3
        )
        assert not list(output.rglob("*.failure.json"))

    script.rename(offline)
    before = events.read_text()
    pd.testing.assert_frame_equal(
        explore_combs_workloads(**kwargs), original, check_exact=True
    )
    assert events.read_text() == before


@pytest.mark.parametrize("workload_var", [None, "request_rate", "max_concurrency"])
@pytest.mark.parametrize("custom_cleanup", [False, True])
def test_zero_completed_results_remain_retryable(
    tmp_path, sweep_commands, workload_var, custom_cleanup
):
    """Successful cleanup cannot make an all-failed inference result complete."""
    from vllm.benchmarks.sweep.serve_workload import run_comb_workload

    script, events = sweep_commands
    port = get_open_ports_list(1)[0]
    command = [
        str(script),
        "serve",
        "--port",
        str(port),
        "--previous-port",
        str(port),
        "--events",
        str(events),
    ]
    bench_cmd = [str(script), "bench", "--port", str(port)]
    kwargs = dict(
        serve_comb=ParameterSweepItem(),
        bench_comb=ParameterSweepItem(),
        link_vars=[],
        num_runs=1,
        dry_run=False,
        warmup_num_prompts=0,
        continue_on_error=True,
    )
    run: Callable[..., list[dict[str, object]] | None]
    if workload_var is None:
        run = run_comb
        kwargs["base_path"] = tmp_path / "results"
    else:
        run = run_comb_workload
        kwargs.update(
            experiment_dir=tmp_path / "results",
            workload_var=workload_var,
            workload_value=1,
        )
    cleanup = []
    if custom_cleanup:
        cleanup = [
            sys.executable,
            "-c",
            "import sys; print('cleanup', file=open(sys.argv[1], 'a'))",
            str(events),
        ]
    with ServerProcess(command, cleanup, show_stdout=True) as server:
        server.wait_until_ready(timeout=10)
        assert run(server, bench_cmd + ["--completed", "0"], **kwargs) == []
        recorded = events.read_text().splitlines()
        if custom_cleanup:
            assert recorded.count("cleanup") == 1
        else:
            resets = [line for line in recorded if json.loads(line)[0] == "reset"]
            assert len(resets) == len(ServerProcess.VLLM_RESET_CACHE_ENDPOINTS)
        output = tmp_path / "results"
        assert not list(output.rglob("run=0.json"))
        assert len(list(output.rglob("run=0.failure.json"))) == 1
        rows = run(server, bench_cmd, **kwargs)
        assert rows and rows[0]["completed"] == 1
        assert not list(output.rglob("*.failure.json"))
        before = events.read_text()
        assert run(None, bench_cmd, **kwargs) == rows
        assert events.read_text() == before
        result = next(output.rglob("run=0.json"))
        cached = json.loads(result.read_text())
        result.write_text(json.dumps({**cached, "completed": 0}))
        assert run(None, bench_cmd, **kwargs) == []
        assert run(server, bench_cmd, **kwargs) == rows
        assert events.read_text() != before
        assert json.loads(result.read_text()) == cached
        cached.pop("completed")
        result.write_text(json.dumps(cached))
        before = events.read_text()
        assert run(None, bench_cmd, **kwargs) == [cached]
        assert events.read_text() == before


def test_resume_after_interruption_runs_missing_measurements(tmp_path, sweep_commands):
    """A partial summary cannot certify completion after a retry is interrupted."""
    script, events = sweep_commands
    port = get_open_ports_list(1)[0]
    unblock = tmp_path / "allow-resets"
    interrupt = tmp_path / "interrupt-before"
    output = tmp_path / "results"
    kwargs = dict(
        serve_cmd=[
            str(script),
            "serve",
            "--events",
            str(events),
            "--allow-resets",
            str(unblock),
        ],
        bench_cmd=[str(script), "bench", "--interrupt-before", str(interrupt)],
        after_bench_cmd=[],
        show_stdout=True,
        server_ready_timeout=10,
        serve_params=ParameterSweep.from_records(
            [{"port": port, "reset_result": "false", "fail_after": 1}]
        ),
        bench_params=ParameterSweep.from_records([{"port": port}]),
        link_vars=[("port", "port")],
        experiment_dir=output,
        num_runs=4,
        warmup_num_prompts=0,
        dry_run=False,
        continue_on_error=True,
    )
    assert list(run_combs(**kwargs)["run_number"]) == [0]
    unblock.touch()
    interrupt.write_text("run=2.json")
    with pytest.raises(KeyboardInterrupt):
        run_combs(**kwargs)
    assert len(list(output.rglob("run=*.json"))) == 2
    assert not list(output.rglob("run=*.failure.json"))

    before = events.read_text().splitlines()
    resumed = run_combs(**kwargs)
    assert list(resumed["run_number"]) == [0, 1, 2, 3]
    assert (
        sum(
            json.loads(line)[0] == "inference"
            for line in events.read_text().splitlines()[len(before) :]
        )
        == 2
    )
    assert not list(output.rglob("run=*.failure.json"))

    before = events.read_text()
    assert list(run_combs(**kwargs)["run_number"]) == [0, 1, 2, 3]
    assert events.read_text() == before
    empty = next(output.rglob("run=2.json"))
    empty.write_text(json.dumps({**json.loads(empty.read_text()), "completed": 0}))
    repaired = run_combs(**kwargs)
    assert list(repaired["completed"]) == [1, 1, 1, 1]
    assert (
        sum(
            json.loads(event)[0] == "inference"
            for event in events.read_text().splitlines()[len(before.splitlines()) :]
        )
        == 1
    )
    assert json.loads(empty.read_text())["completed"] == 1
    # A summary also cannot hide malformed results or a newly requested run/warmup.
    next(output.rglob("run=2.json")).write_text("[]")
    assert list(run_combs(**kwargs)["run_number"]) == [0, 1, 2, 3]
    kwargs["num_runs"] = 5
    assert list(run_combs(**kwargs)["run_number"]) == [0, 1, 2, 3, 4]
    kwargs["num_runs"] = 2
    before = events.read_text()
    assert list(run_combs(**kwargs)["run_number"]) == [0, 1]
    assert events.read_text() == before
    kwargs["warmup_num_prompts"] = 1
    assert list(run_combs(**kwargs)["run_number"]) == [0, 1]
    assert next(output.rglob("warmup.json")).exists()


@pytest.mark.parametrize("kind", ["run", "bench", "workload", "warmup"])
def test_resume_reset_failure_preserves_unvisited_completed_results(
    tmp_path, sweep_commands, kind
):
    """Stopping a server must retain valid cached work beyond the failed retry."""
    script, events = sweep_commands
    port = get_open_ports_list(1)[0]
    sequence = tmp_path / "resets"
    sequence.write_text("false\ntrue\n")
    output = tmp_path / "results"
    kwargs: dict[str, Any] = dict(
        serve_cmd=[
            str(script),
            "serve",
            "--events",
            str(events),
            "--reset-script",
            str(sequence),
        ],
        bench_cmd=[str(script), "bench", "--num-prompts", "4"],
        after_bench_cmd=[],
        show_stdout=True,
        server_ready_timeout=10,
        serve_params=ParameterSweep.from_records(
            [{"port": port, "reset_result": "false"}]
        ),
        bench_params=ParameterSweep.from_records(
            [
                {"port": port, "choice": value}
                for value in ([1, 2] if kind == "bench" else [1])
            ]
        ),
        link_vars=[("port", "port")],
        experiment_dir=output,
        num_runs=1 if kind == "bench" else 2,
        warmup_num_prompts=1 if kind == "warmup" else 0,
        dry_run=False,
        continue_on_error=True,
    )
    run = run_combs
    if kind == "bench":
        good_port = get_open_ports_list(1)[0]
        good_sequence = tmp_path / "good-resets"
        good_sequence.write_text("true\n")
        kwargs["serve_params"] = ParameterSweep.from_records(
            [
                {
                    "port": good_port,
                    "reset_result": "false",
                    "reset_script": str(good_sequence),
                },
                {"port": port, "reset_result": "false"},
            ]
        )
        kwargs["bench_params"] = ParameterSweep.from_records(
            [
                {"port": server_port, "choice": value}
                for server_port in (good_port, port)
                for value in (1, 2)
            ]
        )
    if kind == "workload":
        run = explore_combs_workloads
        kwargs.update(workload_var="max_concurrency", workload_iters=4)
    completed = run(**kwargs)
    assert len(completed) == {"run": 1, "bench": 3, "workload": 7, "warmup": 2}[kind]
    # These files are outside the current run/configuration/workload plan.
    for folder in list(output.iterdir()):
        if folder.is_dir():
            (folder / "run=999.json").write_text('{"completed": 999}')
    stale = output / "SERVE--old-BENCH--old-WL--max_concurrency=999"
    stale.mkdir()
    (stale / "run=0.json").write_text('{"completed": 999}')
    if kind == "workload":
        stale_level = _get_comb_base_path(
            output,
            kwargs["serve_params"][0],
            kwargs["bench_params"][0],
            extra_parts=("WL-", "max_concurrency=999"),
        )
        stale_level.mkdir()
        (stale_level / "run=0.json").write_text('{"completed": 999}')
    before = events.read_text().splitlines()
    sequence.write_text("false\n")
    resumed = run(**kwargs)
    assert resumed.to_dict("records") == completed.to_dict("records")
    assert len(pd.read_csv(output / "summary.csv")) == len(completed)
    assert (
        sum(
            json.loads(line)[0] == "inference"
            for line in events.read_text().splitlines()[len(before) :]
        )
        == 1
    )
    assert list(output.rglob("*.failure.json"))
    if kind == "workload":
        kwargs["workload_iters"] = 3
        narrower = run(**kwargs)
        assert narrower.to_dict("records") == completed[
            completed["max_concurrency"] != 3
        ].to_dict("records")
    if kind in ("run", "warmup"):
        kwargs["num_runs"] = 1
        narrower = run(**kwargs)
        assert narrower.to_dict("records") == completed[
            completed["run_number"] == 0
        ].to_dict("records")
        summary = (
            _get_comb_base_path(
                output, kwargs["serve_params"][0], kwargs["bench_params"][0]
            )
            / "summary.json"
        )
        assert json.loads(summary.read_text()) == narrower.to_dict("records")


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


@pytest.mark.parametrize(
    "header_option,base_option,cross_origin",
    [
        ("--header", "--base-url", False),
        ("--hea", "--base-url", False),
        ("--header", "--base_url", True),
        ("--header", "--base-u", True),
    ],
)
def test_reset_authorization_matches_python_cli_options(
    tmp_path, monkeypatch, header_option, base_option, cross_origin
):
    """Accepted Python options preserve credentials only for the inference server."""
    monkeypatch.setenv("VLLM_USE_RUST_BENCH", "0")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("NETRC", str(tmp_path / "absent-netrc"))
    dataset = tmp_path / "prompts.jsonl"
    dataset.write_text('{"prompt": "hello"}\n')
    inference_calls = []
    reset_calls = []
    authorization = "Bearer benchmark-key"

    async def completions(request):
        inference_calls.append(request.headers.getall("Authorization", []))
        return web.Response(
            content_type="text/event-stream",
            text=(
                'data: {"choices":[{"text":"hello"}]}\n\n'
                'data: {"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    async def reset(request):
        selected = request.headers.getall("Authorization", [])
        reset_calls.append((request.path, selected))
        if not cross_origin and selected != [authorization]:
            return web.Response(status=401)
        return web.json_response({"success": True})

    async def run():
        app = web.Application()
        app.router.add_post("/v1/completions", completions)
        for path in ServerProcess.VLLM_RESET_CACHE_ENDPOINTS:
            app.router.add_post(path, reset)
        remote_app = web.Application()
        remote_app.router.add_post("/v1/completions", completions)
        async with TestServer(app) as managed, TestServer(remote_app) as remote:
            target = remote if cross_origin else managed
            command = [
                "vllm",
                "bench",
                "serve",
                "--port",
                str(managed.port),
                base_option,
                str(target.make_url("")).rstrip("/"),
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
                header_option,
                f"Authorization={authorization}",
            ]
            result = await asyncio.to_thread(
                subprocess.run, command, capture_output=True, text=True, timeout=60
            )
            assert result.returncode == 0, f"{result.stdout}{result.stderr}"
            server = ServerProcess(
                ["vllm", "serve", "stub", "--port", str(managed.port)],
                [],
                show_stdout=True,
            )
            await asyncio.to_thread(server.after_bench, command)

    asyncio.run(run())
    assert inference_calls == [[authorization]]
    assert reset_calls == [
        (path, [] if cross_origin else [authorization])
        for path in ServerProcess.VLLM_RESET_CACHE_ENDPOINTS
    ]
