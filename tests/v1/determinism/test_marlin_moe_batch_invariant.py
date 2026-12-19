# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from utils import skip_if_not_cuda

from tests.kernels.moe.test_moe import MarlinMoEWeightData
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import fused_topk
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.scalar_type import scalar_types

# (name, b_type, group_size, dtype)
SCHEMES = [
    ("awq_int4", scalar_types.uint4, 128, torch.float16),
    ("gptq_int4", scalar_types.uint4b8, 128, torch.float16),
    ("gptq_int8", scalar_types.uint8b128, 128, torch.float16),
    ("mxfp4", scalar_types.float4_e2m1f, 32, torch.bfloat16),
    ("nvfp4", scalar_types.float4_e2m1f, 16, torch.bfloat16),
]


@skip_if_not_cuda
@pytest.mark.parametrize("scheme", SCHEMES, ids=[s[0] for s in SCHEMES])
@pytest.mark.parametrize(
    "n,k,e,topk",
    [(512, 512, 8, 2), (1024, 2048, 8, 2), (1024, 4096, 64, 8)],
    ids=["small", "large", "xlarge"],
)
@pytest.mark.parametrize("batch_size", [4, 16, 64, 257])
def test_marlin_moe_kernel_is_batch_invariant(scheme, n, k, e, topk, batch_size):
    """Each token's output is bitwise identical whether it runs alone or in a
    batch, in either order."""
    _, b_type, group_size, dtype = scheme
    torch.manual_seed(0)
    w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 10
    w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 10
    w1q = MarlinMoEWeightData.make(w1, b_type, group_size)
    w2q = MarlinMoEWeightData.make(w2, b_type, group_size)
    tokens = torch.randn((batch_size, k), device="cuda", dtype=dtype) / 10
    scores = torch.randn((batch_size, e), device="cuda", dtype=dtype)

    def run(a: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
        topk_weights, topk_ids, _ = fused_topk(a, score, topk, False)
        return fused_marlin_moe(
            a,
            w1q.qweight,
            w2q.qweight,
            None,
            None,
            w1q.scales,
            w2q.scales,
            topk_weights,
            topk_ids,
            quant_type_id=b_type.id,
            global_num_experts=e,
            w1_zeros=w1q.zeros,
            w2_zeros=w2q.zeros,
            global_scale1=w1q.global_scale,
            global_scale2=w2q.global_scale,
        )

    with set_current_vllm_config(VllmConfig()):
        alone = torch.cat(
            [run(tokens[i : i + 1], scores[i : i + 1]) for i in range(batch_size)]
        )
        batched = run(tokens, scores)
        flipped = run(tokens.flip(0), scores.flip(0)).flip(0)

    torch.testing.assert_close(batched, alone, rtol=0.0, atol=0.0)
    torch.testing.assert_close(flipped, alone, rtol=0.0, atol=0.0)
