# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 resolves a routed-expert tensor from its expert's mapping entries only,
and must pick the entry a scan of the whole mapping would pick."""

import pytest

from vllm.model_executor.layers.fused_moe.routed_experts import (
    RoutedExperts,
    expert_mapping_candidates,
    index_expert_mapping,
)
from vllm.models.kimi_k3.nvidia.model import (
    make_kimi_k3_mega_moe_expert_params_mapping,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

NUM_EXPERTS = 896
PREFIX = "model.layers.3.block_sparse_moe"
NAMES = [
    f"{PREFIX}.experts.{expert}.{shard}.{suffix}"
    for expert in (0, 1, 11, 111, 895)
    for shard in ("w1", "w2", "w3")
    for suffix in ("weight", "weight_packed", "weight_scale", "input_scale")
] + [
    f"{PREFIX}.experts.{NUM_EXPERTS}.w1.weight_packed",
    f"{PREFIX}.shared_experts.down_proj.weight",
    f"{PREFIX}.gate.weight",
    "model.layers.3.self_attn.o_proj.weight",
]


def first_match(name, mapping):
    return next((entry for entry in mapping if entry[1] in name), None)


@pytest.mark.parametrize(
    "mapping",
    [
        make_kimi_k3_mega_moe_expert_params_mapping(NUM_EXPERTS),
        RoutedExperts.build_expert_params_mapping(
            "w1", "w2", "w3", NUM_EXPERTS, num_redundant_experts=16
        ),
    ],
    ids=["mega_moe", "fused_moe_with_eplb_replicas"],
)
def test_candidates_pick_the_entry_a_full_scan_picks(mapping):
    index = index_expert_mapping(mapping)
    assert index
    for name in NAMES:
        candidates = expert_mapping_candidates(name, mapping, index)
        assert first_match(name, candidates) == first_match(name, mapping), name
        expert = name.partition("experts.")[2].partition(".")[0]
        if expert.isdecimal() and int(expert) < NUM_EXPERTS:
            assert candidates == [
                e for e in mapping if e[1].startswith(f"experts.{expert}.")
            ]
