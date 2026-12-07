# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import subprocess
import sys

import pytest

from vllm.config import ParallelConfig, VllmConfig
from vllm.entrypoints.cli.serve import _supports_direct_launch
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.executor import UniProcExecutor


@pytest.fixture
def serve_parser():
    return make_arg_parser(FlexibleArgumentParser())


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
def test_direct_engine_rejects_unsupported_launch(serve_parser, argv, layout):
    config = VllmConfig(
        parallel_config=ParallelConfig(
            **{"distributed_executor_backend": "mp", **layout}
        )
    )
    assert not _supports_direct_launch(serve_parser.parse_args(argv), config)


def test_headless_runs_eligible_engine_in_process():
    # The invalid handshake fails before EngineCore constructs an executor. On
    # the managed path the parent returns instead of seeing this child error.
    script = """
import zmq
from vllm.entrypoints.cli import serve
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

args = make_arg_parser(FlexibleArgumentParser()).parse_args([])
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
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_headless_uses_manager_for_ineligible_engine():
    script = """
from vllm.entrypoints.cli import serve
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

class ManagedLaunch(Exception):
    pass

def select_manager(**kwargs):
    raise ManagedLaunch

args = make_arg_parser(FlexibleArgumentParser()).parse_args(
    ["--data-parallel-size", "2", "--data-parallel-size-local", "1"]
)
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
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
