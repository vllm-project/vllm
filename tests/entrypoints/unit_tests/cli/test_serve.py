# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the `vllm serve` CLI subcommand."""

import argparse
import subprocess
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from vllm.config import ParallelConfig, VllmConfig
from vllm.entrypoints.cli.serve import (
    ServeSubcommand,
    _supports_direct_launch,
    run_headless,
)
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.executor import UniProcExecutor


class _StopAfterEngineConfig(Exception):
    pass


class _ReachedTarget(Exception):
    pass


def test_headless_imports_reasoning_parser_plugin_before_engine_config():
    plugin_path = "/tmp/custom_reasoning_parser.py"
    args = argparse.Namespace(
        api_server_count=0,
        reasoning_parser_plugin=plugin_path,
        data_parallel_hybrid_lb=False,
    )
    engine_args = MagicMock()

    with (
        patch(
            "vllm.entrypoints.cli.serve.vllm.AsyncEngineArgs.from_cli_args",
            return_value=engine_args,
        ),
        patch(
            "vllm.reasoning.ReasoningParserManager.import_reasoning_parser"
        ) as import_plugin,
    ):

        def create_engine_config(**kwargs):
            import_plugin.assert_called_once_with(plugin_path)
            raise _StopAfterEngineConfig

        engine_args.create_engine_config.side_effect = create_engine_config

        with pytest.raises(_StopAfterEngineConfig):
            run_headless(args)


def test_headless_rejects_hybrid_lb_before_building_engine_config():
    args = argparse.Namespace(
        api_server_count=0,
        reasoning_parser_plugin=None,
        data_parallel_hybrid_lb=True,
    )

    with (
        patch(
            "vllm.entrypoints.cli.serve.vllm.AsyncEngineArgs.from_cli_args"
        ) as from_cli_args,
        pytest.raises(ValueError, match="hybrid_lb is not applicable"),
    ):
        run_headless(args)

    from_cli_args.assert_not_called()


@pytest.fixture
def serve_parser():
    return make_arg_parser(FlexibleArgumentParser())


@pytest.fixture
def local_model(tmp_path):
    from transformers import GPT2Config

    GPT2Config(
        n_layer=1,
        n_head=1,
        n_embd=8,
        vocab_size=16,
        bos_token_id=1,
        eos_token_id=2,
    ).save_pretrained(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("argv", "layout"),
    [
        ([], {"nnodes": 2, "tensor_parallel_size": 2}),
        ([], {"data_parallel_size": 2, "data_parallel_size_local": 1}),
        (["--data-parallel-external-lb"], {}),
        (["--data-parallel-hybrid-lb"], {}),
        (["--data-parallel-start-rank", "0"], {}),
        (["--data-parallel-multi-port-external-lb"], {}),
        (["--headless-client-handshake-address", "ipc:///tmp/client"], {}),
        ([], {"distributed_executor_backend": UniProcExecutor}),
        ([], {"numa_bind": True}),
    ],
    ids=[
        "multinode",
        "dp",
        "external",
        "hybrid",
        "explicit-rank-zero",
        "multi-port",
        "client-handshake",
        "custom",
        "numa",
    ],
)
def test_direct_engine_rejects_unsupported_launch(
    serve_parser, monkeypatch, argv, layout: dict[str, Any]
):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    layout.setdefault("distributed_executor_backend", "mp")
    config = VllmConfig(parallel_config=ParallelConfig(**layout))
    assert not _supports_direct_launch(serve_parser.parse_args(argv), config)


def test_direct_engine_requires_rust_frontend(serve_parser, monkeypatch):
    monkeypatch.delenv("VLLM_USE_RUST_FRONTEND", raising=False)
    config = VllmConfig(
        parallel_config=ParallelConfig(distributed_executor_backend="mp")
    )
    assert not _supports_direct_launch(serve_parser.parse_args([]), config)


def test_headless_runs_eligible_engine_in_process(monkeypatch, local_model):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    # The invalid handshake fails before EngineCore constructs an executor. On
    # the managed path the parent returns instead of seeing this child error.
    script = f"""
import zmq
from vllm.entrypoints.cli import serve
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.launchers.frontend_selection import select_frontend
from vllm.utils.argparse_utils import FlexibleArgumentParser

args = make_arg_parser(FlexibleArgumentParser()).parse_args(
    ["--model", {str(local_model)!r}, "--skip-tokenizer-init"]
)
args.api_server_count = 0
select_frontend(args, headless=True)
serve.get_tcp_uri = lambda *args: "invalid://endpoint"
try:
    serve.run_headless(args)
except zmq.ZMQError as error:
    assert error.errno == zmq.EPROTONOSUPPORT, error
else:
    raise AssertionError("EngineCore did not attempt the handshake in-process")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("argv", "frontend_env"),
    [
        ([], None),
        ([], "0"),
        ([], "auto"),
        (["--shutdown-timeout", "1"], "1"),
        (["--data-parallel-size", "2", "--data-parallel-size-local", "1"], "1"),
    ],
    ids=[
        "default-headless",
        "python-headless",
        "auto-headless",
        "graceful-shutdown",
        "ineligible-engine",
    ],
)
def test_headless_uses_manager_without_direct_launch(
    monkeypatch, local_model, argv, frontend_env
):
    if frontend_env is None:
        monkeypatch.delenv("VLLM_USE_RUST_FRONTEND", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", frontend_env)
    model_args = [*argv, "--model", str(local_model), "--skip-tokenizer-init"]

    script = f"""
from vllm.entrypoints.cli import serve
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.launchers.frontend_selection import select_frontend
from vllm.utils.argparse_utils import FlexibleArgumentParser

class ManagedLaunch(Exception):
    pass

def select_manager(**kwargs):
    raise ManagedLaunch

args = make_arg_parser(FlexibleArgumentParser()).parse_args({model_args!r})
args.api_server_count = 0
select_frontend(args, headless=True)
serve.get_tcp_uri = lambda *args: "invalid://endpoint"
serve.CoreEngineProcManager = select_manager
try:
    serve.run_headless(args)
except ManagedLaunch:
    pass
else:
    raise AssertionError("run_headless did not select CoreEngineProcManager")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "argv",
    [
        ("--api-server-count", "2"),
        ("--data-parallel-size", "2"),
        (
            "--data-parallel-size",
            "4",
            "--data-parallel-size-local",
            "2",
            "--data-parallel-hybrid-lb",
        ),
    ],
)
def test_responses_api_store_rejected_with_multiple_api_servers(
    serve_parser: FlexibleArgumentParser,
    monkeypatch: pytest.MonkeyPatch,
    argv: tuple[str, ...],
):
    """Responses API store is process-local and must fail fast when >1 API server."""
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    monkeypatch.setenv("VLLM_ENABLE_RESPONSES_API_STORE", "1")
    args = serve_parser.parse_args(list(argv))

    with (
        patch(
            "vllm.entrypoints.cli.serve.setup_multiprocess_prometheus",
            side_effect=AssertionError("should fail before prometheus setup"),
        ),
        patch(
            "vllm.entrypoints.cli.serve.setup_server",
            side_effect=AssertionError("should fail before binding sockets"),
        ),
        pytest.raises(
            ValueError,
            match=(
                r"VLLM_ENABLE_RESPONSES_API_STORE.*api_server_count > 1"
                r".*--api-server-count 1"
            ),
        ),
    ):
        ServeSubcommand.cmd(args)


@pytest.mark.parametrize(
    ("argv", "store_env", "target"),
    [
        (("--data-parallel-size", "2", "--api-server-count", "1"), "1", "run_server"),
        (("--data-parallel-size", "2", "--headless"), "1", "run_headless"),
        (("--data-parallel-size", "2"), "0", "setup_multiprocess_prometheus"),
    ],
)
def test_responses_api_store_allowed_without_multiple_api_servers(
    serve_parser: FlexibleArgumentParser,
    monkeypatch: pytest.MonkeyPatch,
    argv: tuple[str, ...],
    store_env: str,
    target: str,
):
    """Single API server, headless mode, or disabled store is not rejected."""
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    monkeypatch.setenv("VLLM_ENABLE_RESPONSES_API_STORE", store_env)
    args = serve_parser.parse_args(list(argv))

    with (
        patch(
            f"vllm.entrypoints.cli.serve.{target}",
            side_effect=_ReachedTarget,
        ),
        pytest.raises(_ReachedTarget),
    ):
        ServeSubcommand.cmd(args)
