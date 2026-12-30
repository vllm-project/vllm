# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel tests for Nemotron Shortcut's routed experts."""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")


@pytest.mark.parametrize("mxfp8", [False, True], ids=["bf16", "mxfp8"])
def test_triton_experts_sum_only_local_routes(mxfp8):
    from vllm.models.nemotron_shortcut.nvidia.moe.kernels import routed_experts

    if mxfp8 and not current_platform.has_device_capability(100):
        pytest.skip("MXFP8 requires native scaled dot products")

    with torch.device("cuda"):
        x = torch.ones(3, 96, dtype=torch.bfloat16)
        eye = torch.eye(96)
        weight = torch.stack([eye, 2 * eye]).to(x.dtype)
        scale = None
        if mxfp8:
            weight = weight.to(torch.float8_e4m3fn)
            scale = torch.full((2, 96, 3), 127, dtype=torch.uint8)
        ids = torch.tensor([[2, 1], [4, 3], [-1, 4]])
        routing = torch.tensor([[0.25, 0.75]] * 3)
        output = routed_experts(x, weight, weight, ids, routing, 2, None, scale, scale)
        # Expert 2 is identity on ones; expert 3 scales by 2² on up and 2 on down.
        expected = torch.tensor([0.25, 6.0, 0.0])[:, None].expand_as(output)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)


@pytest.mark.skipif(
    not any(current_platform.is_device_capability(cap) for cap in (100, 103)),
    reason="The CuTe-DSL MXFP8 experts need SM10x",
)
@pytest.mark.parametrize("tokens", [7, 32])
@pytest.mark.parametrize("hidden,intermediate", [(128, 256), (256, 128)])
@pytest.mark.parametrize("mode", ["default", "ordered", "batch_invariant"])
@torch.inference_mode()
def test_cute_dsl_mxfp8_experts_apply_the_clamp(
    tokens, hidden, intermediate, mode, monkeypatch, default_vllm_config
):
    """The CuTe-DSL MXFP8 experts with a clamp that bites, against a
    reference that quantizes as they do."""
    from torch import nn

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        FusedMoEQuantConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
        mxfp8_e4m3_quantize,
    )
    from vllm.models.nemotron_shortcut.nvidia.moe.config import (
        NemotronShortcutMoEConfig,
    )
    from vllm.models.nemotron_shortcut.nvidia.moe.experts import select_mxfp8_experts
    from vllm.models.nemotron_shortcut.nvidia.moe.flashinfer import (
        NemotronShortcutCuteDslMxfp8Experts,
        has_cute_dsl_mxfp8,
    )

    if not has_cute_dsl_mxfp8():
        pytest.skip("FlashInfer without CuTe-DSL MXFP8 ClampedRelu2")
    monkeypatch.setenv(
        "VLLM_BATCH_INVARIANT", "1" if mode == "batch_invariant" else "0"
    )
    default_vllm_config.additional_config = {
        "nemotron_mxfp8_ordered_finalize": mode == "ordered"
    }
    ordered = mode != "default"
    torch.manual_seed(7)
    device = torch.device("cuda")
    # The model's activation: relu(c * tanh(x / c)) ** 2, not gated. A small c
    # makes the clamp change the output.
    experts, topk, clamp = 8, 8 if ordered else 2, 0.25

    def quantize(value):
        flat = value.reshape(-1, value.shape[-1]).contiguous()
        quant, scales = mxfp8_e4m3_quantize(flat, is_sf_swizzled_layout=False)
        return quant.reshape(value.shape), scales.reshape(*value.shape[:-1], -1)

    weights = nn.Module()
    for name, shape in (
        ("w13", (experts, intermediate, hidden)),
        ("w2", (experts, hidden, intermediate)),
    ):
        quant, scales = quantize(
            torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.1
        )
        weights.register_buffer(f"{name}_weight", quant)
        weights.register_buffer(f"{name}_weight_scale", scales)
    config = NemotronShortcutMoEConfig(
        num_experts=experts,
        experts_per_token=topk,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        num_local_experts=experts,
        num_logical_experts=experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.RELU2_NO_MUL,
        activation_clamp_value=clamp,
        in_dtype=torch.bfloat16,
        device=device,
        routing_method=RoutingMethodType.TopK,
        moe_backend="flashinfer_cutedsl",
    )
    quant_config = FusedMoEQuantConfig.make(
        "mxfp8",
        w1_scale=weights.w13_weight_scale,
        w2_scale=weights.w2_weight_scale,
        block_shape=[1, 32],
        is_scale_swizzled=False,
    )
    selected = select_mxfp8_experts(config)(config, quant_config)
    assert isinstance(selected, NemotronShortcutCuteDslMxfp8Experts)
    kernel = selected
    kernel.process_weights_after_loading(weights)
    x = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    ids = torch.rand(tokens, experts, device=device).topk(topk, dim=-1).indices
    routing = torch.randn(tokens, topk, device=device).softmax(-1)

    def apply(x, ids, routing):
        output = torch.empty_like(x)
        kernel.apply(
            output,
            x,
            weights.w13_weight,
            weights.w2_weight,
            routing,
            ids,
            MoEActivation.RELU2_NO_MUL,
            experts,
            None,
            None,
            None,
            None,
            None,
            None,
            False,
        )
        return output

    output = apply(x, ids, routing)
    if ordered:
        for rows in (torch.arange(tokens, device=device).flip(0), [0]):
            torch.testing.assert_close(
                apply(x[rows], ids[rows], routing[rows]), output[rows], atol=0, rtol=0
            )
        torch.testing.assert_close(apply(x, ids, routing), output, atol=0, rtol=0)
    xref = dequant_mxfp8_to_bf16(*quantize(x)).float()
    w1 = dequant_mxfp8_to_bf16(weights.w13_weight, weights.w13_weight_scale).float()
    w2 = dequant_mxfp8_to_bf16(weights.w2_weight, weights.w2_weight_scale).float()
    expected = torch.zeros_like(output, dtype=torch.float32)
    for expert in range(experts):
        rows, slots = torch.where(ids == expert)
        if rows.numel() == 0:
            continue
        up = F.linear(xref[rows], w1[expert])
        activated = (clamp * torch.tanh(up / clamp)).clamp_min(0).square()
        activated = dequant_mxfp8_to_bf16(*quantize(activated.bfloat16())).float()
        down = F.linear(activated, w2[expert])
        expected.index_add_(0, rows, down * routing[rows, slots, None])
    assert torch.isfinite(output).all()
    error = (output.float() - expected).norm() / expected.norm()
    assert error < 0.05, error.item()

    up, down, alpha = kernel._w1_sf, kernel._w2_sf, kernel._alpha
    assert up is not None and down is not None and alpha is not None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_up = up.clone()
        captured_down = down.clone()

    for a, b in ((123, 124), (125, 122)):
        weights.w13_weight_scale.fill_(a)
        weights.w2_weight_scale.fill_(b)
        kernel.process_weights_after_loading(weights)
        graph.replay()
        assert torch.all(captured_up == a)
        assert torch.all(captured_down == b)
        assert kernel._alpha is alpha


@pytest.mark.parametrize("tokens", [4, 5, 19])
@torch.inference_mode()
def test_bf16_experts_preserve_route_order_on_graph_replay(tokens):
    """Replay changed routes on both sides of the Hopper threshold and across tiles."""
    from vllm.models.nemotron_shortcut.nvidia.moe.kernels import routed_experts

    torch.manual_seed(7)
    with torch.device("cuda"):
        x = torch.randn(tokens, 128, dtype=torch.bfloat16)
        up = torch.randn(4, 256, 128, dtype=x.dtype)
        down = torch.randn(4, 128, 256, dtype=x.dtype)
        ids = torch.tensor([[5, 3, 4]] * len(x), dtype=torch.int32)
        weights = torch.rand(ids.shape)

    # An extra zero intermediate preserves the projection but forces the
    # original unaligned, per-assignment GEMMs on every architecture.
    ref_up = F.pad(up, (0, 0, 0, 1))
    ref_down = F.pad(down, (0, 1))

    routed_experts(x, up, down, ids, weights, 3, 0.5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = routed_experts(x, up, down, ids, weights, 3, 0.5)
    for shift in (0, 1):
        if shift:
            ids[::2, 0] = -1
            ids[1::2, 1] = 7
            weights.uniform_()
        graph.replay()
        expected = routed_experts(x, ref_up, ref_down, ids, weights, 3, 0.5)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
