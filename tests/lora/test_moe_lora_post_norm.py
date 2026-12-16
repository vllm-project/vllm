# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LoRA deltas must enter per-expert normalization before router weighting."""

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm import envs
from vllm.config import LoRAConfig
from vllm.lora.layers import LoRAMapping
from vllm.lora.ops.triton_ops.utils import FUSED_MOE_LORA_TWO_KERNEL_MAX_TOKENS
from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    int4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    check_marlin_supported,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
    marlin_quantize,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(
        not current_platform.is_cuda(), reason="Requires CUDA Punica kernels."
    ),
]

E, N, K, RANK, TOP_K, GROUP_SIZE = 4, 256, 256, 8, 2, 128
DTYPE = torch.bfloat16
ATOL = RTOL = 1e-2


def make_inputs(tokens, device, marlin):
    """CPU generation makes host preflight and all GPU arms use the same data."""
    generator = torch.Generator(device="cpu").manual_seed(7)

    def rand(*shape):
        return (torch.randn(shape, generator=generator, dtype=DTYPE) / 8).to(device)

    def weights(input_dim, output_dim):
        if not marlin:
            weight = rand(E, output_dim, input_dim)
            return weight, weight, None
        integers = torch.randint(-8, 8, (E, input_dim, output_dim), generator=generator)
        # Both endpoints force the quantizer to preserve these dyadic scales.
        integers[:, ::GROUP_SIZE, :] = 7
        integers[:, 1::GROUP_SIZE, :] = -8
        indices = (
            torch.arange(E)[:, None, None]
            + torch.arange(input_dim // GROUP_SIZE)[None, :, None]
            + torch.arange(output_dim)[None, None, :]
        ) % 3
        scales = torch.tensor([1 / 128, 1 / 64, 1 / 32], dtype=DTYPE)[indices]
        original = integers.to(DTYPE) * scales.repeat_interleave(GROUP_SIZE, 1)
        refs, packed, packed_scales = [], [], []
        for expert in range(E):
            ref, quantized, scale = marlin_quantize(
                original[expert], scalar_types.uint4b8, GROUP_SIZE
            )
            # No quantization error is allowed into the comparison budget.
            torch.testing.assert_close(ref, original[expert], rtol=0, atol=0)
            refs.append(ref.T)
            packed.append(quantized)
            packed_scales.append(scale)
        return tuple(
            torch.stack(items).contiguous().to(device)
            for items in (refs, packed, packed_scales)
        )

    x = rand(tokens, K)
    ref1, w1, s1 = weights(K, N)
    ref2, w2, s2 = weights(N, K)
    a1, b1 = rand(1, E, RANK, K), rand(1, E, N, RANK)
    a2, b2 = rand(1, E, RANK, N), rand(1, E, K, RANK)
    routes = torch.tensor([[0, 1], [2, 3], [1, 2], [3, 0]], dtype=torch.int32)
    routing = torch.tensor([[0.125, 0.875], [0.75, 0.25], [0.375, 0.625], [0.5, 0.5]])
    rows = torch.arange(tokens) % 4
    return {
        "x": x,
        "ref1": ref1,
        "ref2": ref2,
        "w1": w1,
        "w2": w2,
        "s1": s1,
        "s2": s2,
        "a1": a1,
        "b1": b1,
        "a2": a2,
        "b2": b2,
        "ids": routes[rows].to(device),
        "weights": routing[rows].to(device),
        "mapping": tuple(int(i % 4 < 2) for i in range(tokens)),
    }


def rms_norm(values):
    values = values.float()
    return values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-5)


def reference(data, with_lora, normalize):
    """Separate dense expert matmuls over the reference weights."""
    x = data["x"]
    result = torch.zeros_like(x, dtype=torch.float32)
    active = torch.tensor(data["mapping"], device=x.device, dtype=DTYPE)
    for expert in range(E):
        rows, slots = (data["ids"] == expert).nonzero(as_tuple=True)
        selected = x[rows]
        up = selected @ data["ref1"][expert].T
        if with_lora:
            delta = (selected @ data["a1"][0, expert].T) @ data["b1"][0, expert].T
            up += delta * active[rows, None]
        hidden = up.relu().square()
        down = hidden @ data["ref2"][expert].T
        if with_lora:
            delta = (hidden @ data["a2"][0, expert].T) @ data["b2"][0, expert].T
            down += delta * active[rows, None]
        route = rms_norm(down) if normalize else down.float()
        result.index_add_(0, rows, route * data["weights"][rows, slots, None])
    return result


def make_experts(data, marlin):
    config = make_dummy_moe_config(
        num_experts=E,
        experts_per_token=TOP_K,
        hidden_dim=K,
        intermediate_size=N,
        activation=MoEActivation.RELU2_NO_MUL,
    )
    if not marlin:
        return TritonExperts(config, FUSED_MOE_UNQUANTIZED_CONFIG)
    quant = int4_w4a16_moe_quant_config(
        data["s1"], data["s2"], block_shape=[0, GROUP_SIZE]
    )
    experts = MarlinExperts(config, quant)
    assert experts.quant_type_id == scalar_types.uint4b8.id
    return experts


@pytest.mark.parametrize(
    "backend,tokens,with_lora,dual_stream",
    [
        pytest.param("triton", 4, True, False, id="triton"),
        pytest.param("triton", 4, True, True, id="triton-dual-stream"),
        *[
            pytest.param("marlin", tokens, enabled, False)
            for tokens in (4, FUSED_MOE_LORA_TWO_KERNEL_MAX_TOKENS + 1)
            for enabled in (False, True)
        ],
    ],
)
@pytest.mark.parametrize("normalize", [False, True], ids=["plain", "norm"])
@torch.inference_mode()
def test_lora_precedes_expert_norm(
    default_vllm_config, backend, tokens, with_lora, dual_stream, normalize
):
    marlin = backend == "marlin"
    if marlin:
        if not current_platform.has_device_capability(80):
            pytest.skip("Marlin INT4 with BF16 activations requires SM80+")
        assert not envs.VLLM_BATCH_INVARIANT
        assert check_marlin_supported(scalar_types.uint4b8, GROUP_SIZE)
    data = make_inputs(tokens, "cuda", marlin)
    experts = make_experts(data, marlin)

    if with_lora:
        config = LoRAConfig(max_loras=1, max_lora_rank=RANK, lora_dtype=DTYPE)
        punica = PunicaWrapperGPU(tokens, tokens, device="cuda", lora_config=config)
        punica.update_metadata(
            LoRAMapping(data["mapping"], data["mapping"], is_prefill=True),
            [1],
            max_loras=2,
            vocab_size=1,
        )
        experts.set_lora_context(
            MoELoRAContext(
                w13_lora_a_stacked=(data["a1"],),
                w13_lora_b_stacked=(data["b1"],),
                w2_lora_a_stacked=(data["a2"],),
                w2_lora_b_stacked=(data["b2"],),
                adapter_enabled=torch.ones(2, dtype=torch.int32, device="cuda"),
                max_loras=1,
                top_k=TOP_K,
                w13_num_slices=1,
                fully_sharded=False,
                tp_rank=0,
                tp_size=1,
                local_num_experts=E,
                punica_wrapper=punica,
                use_tuned_config=False,
                aux_stream=torch.cuda.Stream() if dual_stream else None,
                events=tuple(torch.cuda.Event() for _ in range(4))
                if dual_stream
                else None,
            )
        )

    def finalize(routes, output):
        normalized = rms_norm(routes.gemm2_permuted).view(tokens, TOP_K, K)
        output.copy_((normalized * routes.expert_weights[..., None]).sum(1))

    if normalize:
        experts.post_gemm2_hook = finalize
    expected = reference(data, with_lora, normalize)
    assert torch.isfinite(expected).all()
    if with_lora:
        base = reference(data, False, normalize)
        assert (expected - base).abs().max().item() > 10 * ATOL
    shapes = experts.workspace_shapes(
        tokens, N, K, TOP_K, E, E, None, MoEActivation.RELU2_NO_MUL
    )
    workspace13, workspace2, output = [
        torch.empty(shape, device="cuda", dtype=DTYPE) for shape in shapes
    ]
    experts.apply(
        output=output,
        hidden_states=data["x"],
        w1=data["w1"],
        w2=data["w2"],
        topk_weights=data["weights"],
        topk_ids=data["ids"],
        activation=MoEActivation.RELU2_NO_MUL,
        global_num_experts=E,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=workspace13,
        workspace2=workspace2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.float(), expected, rtol=RTOL, atol=ATOL)
