# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import errno
import os
import socket
import struct
import subprocess
import sys

import pytest

from vllm.config import ParallelConfig, VllmConfig
from vllm.entrypoints.cli.direct_engine import (
    _POLICY_FD_ENV,
    _supports_direct_launch,
    try_run_direct_engine,
)
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.platforms import current_platform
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
        ([], {"distributed_executor_backend": UniProcExecutor}),
        ([], {"numa_bind": True}),
    ],
    ids=[
        "multinode",
        "dp",
        "external",
        "hybrid",
        "explicit-rank-zero",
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


def test_ineligible_direct_engine_closes_policy_socket(serve_parser, monkeypatch):
    config = VllmConfig(parallel_config=ParallelConfig(numa_bind=True))
    reader, writer = socket.socketpair(type=socket.SOCK_DGRAM)
    with reader, writer:
        fd = writer.detach()
        monkeypatch.setenv(_POLICY_FD_ENV, str(fd))
        assert not try_run_direct_engine(
            serve_parser.parse_args([]), config, UniProcExecutor, "unused", False
        )
        assert _POLICY_FD_ENV not in os.environ
        with pytest.raises(OSError) as closed:
            os.fstat(fd)
        assert closed.value.errno == errno.EBADF


@pytest.mark.parametrize(("timeout", "grace"), [(30, "9"), (0, None), (0, "3")])
def test_direct_engine_sends_only_abort_cleanup_grace(timeout, grace):
    # A failing external handshake reaches the real EngineCore entry without a model.
    script = """
import os
import sys
import zmq
from vllm.config import ParallelConfig, VllmConfig
from vllm.entrypoints.cli.direct_engine import _POLICY_FD_ENV, try_run_direct_engine
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.executor import UniProcExecutor

args = make_arg_parser(FlexibleArgumentParser()).parse_args([])
config = VllmConfig(parallel_config=ParallelConfig(numa_bind=False),
                    shutdown_timeout=int(sys.argv[1]))
try:
    try_run_direct_engine(args, config, UniProcExecutor, "invalid://endpoint", False)
except zmq.ZMQError as error:
    assert error.errno == zmq.EPROTONOSUPPORT, error
    assert _POLICY_FD_ENV not in os.environ
else:
    raise AssertionError("EngineCore did not attempt the handshake")
"""
    reader, writer = socket.socketpair(type=socket.SOCK_DGRAM)
    with reader, writer:
        env = dict(os.environ, VLLM_WORKER_MULTIPROC_METHOD="spawn")
        env[_POLICY_FD_ENV] = str(writer.fileno())
        if grace is None:
            env.pop("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", None)
        else:
            env["VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"] = grace
        result = subprocess.run(
            [sys.executable, "-c", script, str(timeout)],
            env=env,
            pass_fds=(writer.fileno(),),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        reader.settimeout(2)
        default_grace = 15.0 if current_platform.is_rocm() else 0.0
        abort_grace = default_grace if grace is None else float(grace)
        expected = 0.0 if timeout else abort_grace
        assert reader.recv(16) == struct.pack("!d", expected)
