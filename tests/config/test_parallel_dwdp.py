# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`ParallelConfig.dwdp` / `dwdp_dir` (DWDP of a DEP prefill engine): default off,
validated layout, the pairing directory kept out of the config hash, and the
`--dwdp` / `--dwdp-dir` CLI flags."""

import pytest

from vllm.config import ParallelConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser

pytestmark = pytest.mark.cpu_test


def test_dwdp_defaults_to_off():
    config = ParallelConfig()
    assert config.dwdp == "off" and config.dwdp_dir is None
    assert EngineArgs.dwdp == "off" and EngineArgs.dwdp_dir is None


@pytest.mark.parametrize("mode", ["dense", "expert"])
def test_dwdp_needs_a_dep_engine(mode):
    kwargs = {"dwdp_dir": "/tmp/dwdp"} if mode == "expert" else {}
    with pytest.raises(ValueError, match="needs a DEP engine"):
        ParallelConfig(dwdp=mode, tensor_parallel_size=2, **kwargs)
    with pytest.raises(ValueError, match="needs a DEP engine"):
        ParallelConfig(dwdp=mode, **kwargs)


def test_dwdp_dir_only_with_expert():
    with pytest.raises(ValueError, match="only used with"):
        ParallelConfig(dwdp_dir="/tmp/dwdp")


def test_dwdp_rejects_unknown_mode():
    with pytest.raises(ValueError):
        ParallelConfig(dwdp="experts")


def test_dwdp_dir_is_not_hashed():
    """The pairing directory is per run; the mode changes the computation."""
    a = ParallelConfig(data_parallel_size=2, dwdp="expert", dwdp_dir="/tmp/a")
    b = ParallelConfig(data_parallel_size=2, dwdp="expert", dwdp_dir="/tmp/b")
    # Upstream replaced compute_hash with compile_factors (hashed by the caller).
    assert a.compile_factors() == b.compile_factors()
    assert a.compile_factors() != ParallelConfig(data_parallel_size=2).compile_factors()


def test_dwdp_cli_flags():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(["--dwdp", "expert", "--dwdp-dir", "/tmp/pair"])
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.dwdp == "expert" and engine_args.dwdp_dir == "/tmp/pair"
    with pytest.raises(SystemExit):
        parser.parse_args(["--dwdp", "experts"])
