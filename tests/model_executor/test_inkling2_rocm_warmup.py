# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.warmup import inkling2_rocm_warmup as warmup
from vllm.platforms import current_platform


@pytest.mark.cpu_test
def test_warmup_sizes_cover_moe_plans_and_query_classes() -> None:
    sizes = warmup._warmup_sizes([1, 2, 129, 385], max_num_reqs=256, max_tokens=8192)
    assert sizes == [1, 2, 129, 256, 385, 512, 1024, 2048, 4096, 8192]
    # Query classes are capped at the token budget.
    assert warmup._warmup_sizes([], max_num_reqs=256, max_tokens=1000)[-1] == 1000


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm Inkling 2 MoE")
def test_moe_token_counts_start_every_plan(dist_init) -> None:
    """One warm-up size starts each launch plan of a real Inkling 2 ROCm
    expert layer, plus 2 (past Triton's size-1 specialization)."""
    from vllm.models.inkling2.amd.moe import Inkling2MoE

    config = SimpleNamespace(
        hidden_size=512,
        intermediate_size=256,
        n_routed_experts=16,
        n_shared_experts=0,
        num_experts_per_tok=8,
        route_scale=8.0,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        use_gate_bias=True,
    )
    with torch.device("cuda"):
        model = torch.nn.Sequential(Inkling2MoE(config))
    experts = model[0].experts
    counts = warmup._moe_token_counts(SimpleNamespace(get_model=lambda: model), 8192)

    def key(n: int) -> tuple[int, int]:
        plan = experts.plan(n)
        return plan.tile, plan.ctas_pow2

    first: dict[tuple[int, int], int] = {}
    for n in range(1, 8193):
        first.setdefault(key(n), n)
    assert set(counts) == set(first.values()) | {2}
