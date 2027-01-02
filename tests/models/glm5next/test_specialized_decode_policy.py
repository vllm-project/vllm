# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""H20-class SM90 parts fall back cluster-launch decode stages to stock."""

from vllm.models.glm5next.nvidia.specialized_decode.policy import (
    DEFAULT,
    _SM90_OVERRIDES,
    Policy,
    _sm90_cluster_overrides,
)


def _sm90_policy(num_sms: int) -> Policy:
    return Policy(DEFAULT | _SM90_OVERRIDES | _sm90_cluster_overrides(num_sms))


def test_h20_sm90_policy_uses_stock_cluster_stages():
    policy = _sm90_policy(78)
    assert policy("boundary", 64) is None
    assert not policy.enabled("dsa_indexer")
    assert policy("kda", 4) == "split"
    assert policy("moe", 64) == "grouped"
    assert policy("shared_expert", 1) == "cute"
    assert policy("dense_mlp", 1) == "cute"


def test_h100_sm90_policy_keeps_cluster_stages():
    for num_sms in (114, 132):
        policy = _sm90_policy(num_sms)
        assert policy("boundary", 64) == 5
        assert policy("dsa_indexer", 16) == "cute"
        assert policy("kda", 4) == "split"
