# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import socket
import subprocess
import time
from functools import partial

import pytest

from vllm import LLM
from vllm.benchmarks import startup
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.network_utils import get_open_port


@pytest.mark.benchmark
def test_bench_startup():
    command = [
        "vllm",
        "bench",
        "startup",
        "--num-iters-cold",
        "1",
        "--num-iters-warmup",
        "1",
        "--num-iters-warm",
        "1",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout)
    print(result.stderr)

    assert result.returncode == 0, f"Benchmark failed: {result.stderr}"


@pytest.mark.benchmark
def test_bench_startup_serves_matching_completion_after_restart(tmp_path):
    port = get_open_port()
    output = tmp_path / "startup.json"
    cmd = [
        "vllm",
        "bench",
        "startup",
        "--serve-cmd",
        f"vllm serve facebook/opt-125m --enforce-eager --port {port}",
        "--num-iters-cold",
        "1",
        "--num-iters-warmup",
        "0",
        "--num-iters-warm",
        "1",
        "--output-json",
        str(output),
    ]
    subprocess.run(cmd, check=True, timeout=900)
    results = json.loads(output.read_text())
    for phase in ("cold", "warm"):
        assert results[f"{phase}_verified_starts"] == 1
        (ready,) = results[f"{phase}_ready_times"]
        (first_token,) = results[f"{phase}_first_token_times"]
        assert 0 < ready < first_token
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()


def _report_large_startup_error(_engine_args, result_path):
    result_path.write_text(json.dumps("startup error " * 40_000), encoding="utf-8")


def test_engine_startup_reports_large_child_error(monkeypatch, tmp_path):
    monkeypatch.setattr(
        startup, "run_startup_in_subprocess", _report_large_startup_error
    )
    with pytest.raises(RuntimeError) as exc_info:
        startup._run_engine_startup_iteration(EngineArgs(model=str(tmp_path)))
    assert str(exc_info.value) == "Subprocess failed: " + "startup error " * 40_000


_RELEASE_DEADLINE_S = 20


def _exit_with_forked_worker(_engine_args, _result, *, release, exiting):
    # The forked worker retains any IPC descriptors inherited from the child.
    if os.fork() == 0:
        deadline = time.monotonic() + _RELEASE_DEADLINE_S
        while not release.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        os._exit(0)
    exiting.write_text(str(time.monotonic()))
    os._exit(9)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_engine_startup_reports_exit_with_forked_worker(monkeypatch, tmp_path):
    release = tmp_path / "release"
    exiting = tmp_path / "exiting"
    monkeypatch.setattr(
        startup,
        "run_startup_in_subprocess",
        partial(_exit_with_forked_worker, release=release, exiting=exiting),
    )
    try:
        with pytest.raises(
            RuntimeError, match="Subprocess did not return a result"
        ) as exc:
            startup._run_engine_startup_iteration(EngineArgs(model=str(tmp_path)))
        assert time.monotonic() - float(exiting.read_text()) < _RELEASE_DEADLINE_S / 2
        assert "exit code 9" in str(exc.value)
    finally:
        release.touch()


def _exit_with_partial_result(_engine_args, result_path):
    result_path.write_text('{"total_startup_time":', encoding="utf-8")
    os._exit(9)


def test_engine_startup_reports_partial_result(monkeypatch, tmp_path):
    monkeypatch.setattr(startup, "run_startup_in_subprocess", _exit_with_partial_result)
    with pytest.raises(
        RuntimeError, match=r"Subprocess did not return a result \(exit code 9\)"
    ):
        startup._run_engine_startup_iteration(EngineArgs(model=str(tmp_path)))


def test_engine_startup_preserves_exception_traceback(monkeypatch, tmp_path):
    def fail(_engine_args):
        raise AssertionError()

    monkeypatch.setattr(LLM, "from_engine_args", fail)
    result_path = tmp_path / "result.json"
    startup.run_startup_in_subprocess(EngineArgs(model=str(tmp_path)), result_path)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert "Traceback (most recent call last)" in result
    assert "in fail" in result
    assert "AssertionError" in result


def _report_startup_metrics(_engine_args, result_path):
    result_path.write_text(
        json.dumps(
            {
                "total_startup_time": 2.0,
                "compilation_time": 1.0,
                "encoder_compilation_time": 0.0,
            }
        ),
        encoding="utf-8",
    )


def test_engine_startup_returns_metrics(monkeypatch, tmp_path):
    monkeypatch.setattr(startup, "run_startup_in_subprocess", _report_startup_metrics)
    assert startup._run_engine_startup_iteration(EngineArgs(model=str(tmp_path))) == {
        "total_startup_time": 2.0,
        "compilation_time": 1.0,
        "encoder_compilation_time": 0.0,
        "startup_timing": {},
    }
