# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import ParallelConfig


@pytest.mark.parametrize(
    ("env_ip", "expected"),
    [(None, "10.0.0.5"), ("10.0.0.9", "10.0.0.9")],
)
def test_parallel_config_dp1_master_ip(monkeypatch, env_ip, expected):
    """At DP=1 the env fallback must not clobber the master IP resolved by
    the engine args (the Ray node IP) unless VLLM_DP_MASTER_IP is set."""
    if env_ip is None:
        monkeypatch.delenv("VLLM_DP_MASTER_IP", raising=False)
    else:
        monkeypatch.setenv("VLLM_DP_MASTER_IP", env_ip)
    config = ParallelConfig(
        data_parallel_size=1,
        data_parallel_size_local=1,
        data_parallel_backend="ray",
        data_parallel_master_ip="10.0.0.5",
    )
    assert config.data_parallel_master_ip == expected
