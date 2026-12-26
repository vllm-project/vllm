# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LoRA deltas must enter per-expert normalization before router weighting."""

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.config import LoRAConfig
from vllm.lora.layers import LoRAMapping
from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
)
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.platforms import current_platform

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(
        not current_platform.is_cuda(),
        reason="This regression exercises the CUDA Punica and Triton kernels.",
    ),
]


@pytest.mark.parametrize("dual_stream", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
@torch.inference_mode()
def test_lora_precedes_expert_norm(default_vllm_config, dual_stream, normalize):
    """Mixed base/adapter rows preserve the post-GEMM2 consumer's contract."""
    m, e, n, k, rank, top_k = 4, 4, 128, 128, 8, 2
    dtype, device = torch.bfloat16, "cuda"
    generator = torch.Generator(device=device).manual_seed(7)

    def rand(*shape):
        return torch.randn(shape, generator=generator, dtype=dtype, device=device) / 8

    x, w1, w2 = rand(m, k), rand(e, n, k), rand(e, k, n)
    a1, b1 = rand(1, e, rank, k), rand(1, e, n, rank)
    a2, b2 = rand(1, e, rank, n), rand(1, e, k, rank)
    ids = torch.tensor([[0, 1], [2, 3], [1, 2], [3, 0]], device=device)
    ids = ids.to(torch.int32)
    weights = torch.tensor(
        [[0.125, 0.875], [0.75, 0.25], [0.375, 0.625], [0.5, 0.5]],
        device=device,
    )
    config = LoRAConfig(max_loras=1, max_lora_rank=rank, lora_dtype=dtype)
    punica = PunicaWrapperGPU(m, m, device=device, lora_config=config)
    punica.update_metadata(
        LoRAMapping((1, 1, 0, 0), (1, 1, 0, 0), is_prefill=True),
        [1],
        max_loras=2,
        vocab_size=1,
    )
    context = MoELoRAContext(
        w13_lora_a_stacked=(a1,),
        w13_lora_b_stacked=(b1,),
        w2_lora_a_stacked=(a2,),
        w2_lora_b_stacked=(b2,),
        adapter_enabled=torch.ones(2, dtype=torch.int32, device=device),
        max_loras=1,
        top_k=top_k,
        w13_num_slices=1,
        fully_sharded=False,
        tp_rank=0,
        tp_size=1,
        local_num_experts=e,
        punica_wrapper=punica,
        use_tuned_config=False,
        aux_stream=torch.cuda.Stream() if dual_stream else None,
        events=tuple(torch.cuda.Event() for _ in range(4)) if dual_stream else None,
    )
    moe_config = make_dummy_moe_config(
        num_experts=e,
        experts_per_token=top_k,
        hidden_dim=k,
        intermediate_size=n,
        activation=MoEActivation.RELU2_NO_MUL,
    )
    experts = TritonExperts(moe_config, FUSED_MOE_UNQUANTIZED_CONFIG)
    experts.set_lora_context(context)

    def rms_norm(routes):
        routes = routes.float()
        return routes * torch.rsqrt(routes.square().mean(-1, keepdim=True) + 1e-5)

    def finalize(routes, output):
        normalized = rms_norm(routes.gemm2_permuted).view(m, top_k, k)
        output.copy_((normalized * routes.expert_weights[..., None]).sum(1))

    if normalize:
        experts.post_gemm2_hook = finalize
    shapes = experts.workspace_shapes(
        m, n, k, top_k, e, e, None, MoEActivation.RELU2_NO_MUL
    )
    workspace13, workspace2, output = [
        torch.empty(shape, device=device, dtype=dtype) for shape in shapes
    ]
    experts.apply(
        output=output,
        hidden_states=x,
        w1=w1,
        w2=w2,
        topk_weights=weights,
        topk_ids=ids,
        activation=MoEActivation.RELU2_NO_MUL,
        global_num_experts=e,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=workspace13,
        workspace2=workspace2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )

    expected = torch.zeros(m, k, dtype=torch.float32, device=device)
    for token in range(m):
        for slot in range(top_k):
            expert = ids[token, slot].item()
            up = x[token] @ w1[expert].T
            if token < 2:
                up += (x[token] @ a1[0, expert].T) @ b1[0, expert].T
            hidden = up.relu().square()
            down = hidden @ w2[expert].T
            if token < 2:
                down += (hidden @ a2[0, expert].T) @ b2[0, expert].T
            route = rms_norm(down) if normalize else down.float()
            expected[token] += route * weights[token, slot]
    torch.testing.assert_close(output.float(), expected, rtol=1e-2, atol=1e-2)
