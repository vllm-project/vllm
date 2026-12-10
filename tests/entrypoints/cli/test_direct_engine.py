# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import subprocess
import sys
from typing import Any

import pytest

from vllm.config import ParallelConfig, VllmConfig
from vllm.entrypoints.cli.serve import _supports_direct_launch
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.executor import UniProcExecutor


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
from vllm.utils.argparse_utils import FlexibleArgumentParser

args = make_arg_parser(FlexibleArgumentParser()).parse_args(
    ["--model", {str(local_model)!r}, "--skip-tokenizer-init"]
)
args.api_server_count = 0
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
    ("argv", "rust_frontend"),
    [
        ([], False),
        (["--data-parallel-size", "2", "--data-parallel-size-local", "1"], True),
    ],
    ids=["plain-headless", "ineligible-engine"],
)
def test_headless_uses_manager_without_direct_launch(
    monkeypatch, local_model, argv, rust_frontend
):
    if rust_frontend:
        monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    else:
        monkeypatch.delenv("VLLM_USE_RUST_FRONTEND", raising=False)
    model_args = [*argv, "--model", str(local_model), "--skip-tokenizer-init"]

    script = f"""
from vllm.entrypoints.cli import serve
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

class ManagedLaunch(Exception):
    pass

def select_manager(**kwargs):
    raise ManagedLaunch

args = make_arg_parser(FlexibleArgumentParser()).parse_args({model_args!r})
args.api_server_count = 0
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
