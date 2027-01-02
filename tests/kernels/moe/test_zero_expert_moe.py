# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FusedMoEFactory with zero experts.

Verifies that:
- The ZeroExpertRouter is properly created and used as the layer router.
- A forward pass through FusedMoEFactory with zero experts produces correct output.
- The output decomposes correctly into real expert + zero expert contributions.

Note: tests generated with Claude.
"""

import pytest
import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.fused_moe.fused_moe import zero_experts_compute_triton
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.v1.worker.workspace import init_workspace_manager


@pytest.fixture(params=["default", "aiter"])
def moe_backend(request, monkeypatch):
    if request.param == "aiter":
        if not is_aiter_found_and_supported():
            pytest.skip("Requires AITER")
        monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
        rocm_aiter_ops.refresh_env_variables()
    yield request.param
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


@pytest.fixture
@override_parallel_groups(SingleRankGroup())
def zero_expert_moe(default_vllm_config):
    """Create a FusedMoEFactory layer with zero experts."""
    num_experts = 4
    top_k = 2
    hidden_size = 256
    intermediate_size = 512
    zero_expert_num = 1

    e_score_correction_bias = torch.zeros(
        num_experts + zero_expert_num,
        dtype=torch.float32,
        device="cuda",
    )

    vllm_config = VllmConfig()
    vllm_config.compilation_config.static_forward_context = dict()

    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
        init_workspace_manager(torch.accelerator.current_device_index())

        layer = FusedMoEFactory(
            zero_expert_type="identity",
            e_score_correction_bias=e_score_correction_bias,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            params_dtype=torch.bfloat16,
            prefix="test_zero_expert_moe",
            renormalize=False,
            routed_scaling_factor=1.0,
            scoring_func="softmax",
        ).cuda()

        layer._quant_method.process_weights_after_loading(layer.routed_experts)

        yield layer, vllm_config


def _zero_expert_identity_reference(
    expert_indices: torch.Tensor,
    expert_scales: torch.Tensor,
    num_experts: int,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Plain-PyTorch ground truth for the identity zero-expert output:
    output[t] = hidden_states[t] * sum_k(scales[t, k] where index[t, k] >= num_experts).
    """
    zero_scales = expert_scales.clone()
    zero_scales[expert_indices < num_experts] = 0.0
    scale_sum = zero_scales.sum(dim=-1, keepdim=True)
    return (hidden_states.float() * scale_sum).to(hidden_states.dtype)


def _make_zero_expert_routing(num_tokens, top_k, num_experts, num_zero_experts):
    """Build deterministic routing that exercises the identity kernel on purpose.

    Row ``r`` is assigned ``1 + (r % top_k)`` zero-expert slots (indices
    ``>= num_experts``), so across the matrix rows have exactly one and several
    zero experts. When ``num_tokens > 1`` the last row is given *no* zero expert
    (all-normal), so the "sum of zero-expert scales is 0 -> output row is all
    zeros" path is covered too. Every other row has at least one zero-expert slot
    with a strictly positive scale, so a dropped tail block (which would leave 0
    there) is always distinguishable from the reference -- including the
    ``num_tokens=1`` case, which random routing could otherwise leave with no
    zero expert at all.

    Returns int64 ``expert_indices`` and positive fp32 ``expert_scales``, both on
    CUDA, shaped ``[num_tokens, top_k]``.
    """
    indices = torch.empty(num_tokens, top_k, dtype=torch.int64)
    for r in range(num_tokens):
        n_zero = 0 if (num_tokens > 1 and r == num_tokens - 1) else 1 + (r % top_k)
        for k in range(top_k):
            if k < n_zero:
                # Cycle through the distinct zero-expert ids.
                indices[r, k] = num_experts + (k % num_zero_experts)
            else:
                indices[r, k] = k % num_experts  # a normal expert
    # Strictly positive, varied scales (0.1 .. 0.7) so the written value is
    # non-zero wherever a zero expert is routed.
    flat = torch.arange(num_tokens * top_k, dtype=torch.float32)
    scales = ((flat % 7) + 1).reshape(num_tokens, top_k) * 0.1
    return indices.cuda(), scales.cuda()


@pytest.mark.parametrize("num_tokens", [1, 7, 128])
# Includes dims that are NOT multiples of the kernel's BLOCK_SIZE (256) and one
# below it: the old floor-division grid (hidden_dim // BLOCK_SIZE) dropped the
# tail block (and produced grid=0, i.e. all-zeros, for hidden_dim < 256). The
# ceil-div grid must now write every element for these shapes.
@pytest.mark.parametrize("hidden_dim", [200, 257, 300, 768, 1000, 4096, 7168])
@pytest.mark.parametrize("top_k", [2, 8])
def test_zero_expert_identity_kernel_covers_all_dims(num_tokens, hidden_dim, top_k):
    """zero_experts_compute_triton must match the PyTorch reference for arbitrary
    hidden dims, including non-multiples of BLOCK_SIZE and dims below it."""
    torch.manual_seed(0)
    num_experts = 8
    num_zero_experts = 2  # indices >= num_experts are zero experts

    hidden_states = torch.randn(
        num_tokens, hidden_dim, dtype=torch.float16, device="cuda"
    )
    expert_indices, expert_scales = _make_zero_expert_routing(
        num_tokens, top_k, num_experts, num_zero_experts
    )

    expected = _zero_expert_identity_reference(
        expert_indices, expert_scales, num_experts, hidden_states
    )

    # zero_experts_compute_triton mutates its index/scale args in place; pass clones.
    out = zero_experts_compute_triton(
        expert_indices.clone(),
        expert_scales.clone(),
        num_experts,
        "identity",
        hidden_states,
    )

    assert out.shape == hidden_states.shape
    assert not torch.isnan(out).any(), "kernel produced NaNs"
    torch.testing.assert_close(out, expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("num_tokens", [1, 32])
def test_zero_expert_moe_router_is_zero_expert_router(zero_expert_moe, num_tokens):
    """Verify that FusedMoEFactory with zero_expert_type creates a ZeroExpertRouter."""
    layer, _ = zero_expert_moe
    assert isinstance(layer.router, ZeroExpertRouter), (
        f"Expected ZeroExpertRouter but got {type(layer.router).__name__}."
    )


# @pytest.mark.parametrize("num_tokens", [1, 32])
# def test_zero_expert_moe_no_custom_routing_fn(zero_expert_moe, num_tokens):
#    """Verify that custom_routing_function is not set (routing is handled
#    by ZeroExpertRouter, not a memoizing closure)."""
#    layer, _ = zero_expert_moe
#    #assert layer.custom_routing_function is None


@pytest.mark.parametrize("num_tokens", [1, 32])
def test_zero_expert_moe_forward(zero_expert_moe, num_tokens):
    """Run a forward pass through FusedMoEFactory with zero experts
    and verify output shape.
    """
    layer, vllm_config = zero_expert_moe

    hidden_size = layer.routed_experts.hidden_size
    num_experts = 4
    zero_expert_num = 1
    total_experts = num_experts + zero_expert_num

    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda"
    )
    router_logits = torch.randn(
        num_tokens, total_experts, dtype=torch.float32, device="cuda"
    )

    # Initialize weights to small random values to avoid NaN from
    # uninitialized memory.
    with torch.no_grad():
        for param in layer.parameters():
            if param.dtype.is_floating_point:
                param.normal_(0, 0.01)

    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
        get_forward_context().all_moe_layers = None
        output = layer.forward(hidden_states, router_logits)

    assert output.shape == hidden_states.shape, (
        f"Expected output shape {hidden_states.shape}, got {output.shape}"
    )
    assert output.dtype == hidden_states.dtype
    assert not torch.isnan(output).any(), "Output contains NaN values"


@pytest.mark.parametrize("num_tokens", [1, 32])
def test_zero_expert_moe_output_decomposition(zero_expert_moe, num_tokens):
    """Validate that the FusedMoEFactory output equals a plain FusedMoEFactory
    output (real experts only) plus the zero expert contribution.

    The key invariant is:
        zero_layer.forward(h, r_full) == plain_layer.forward(h, r_real)
                                         + zero_expert_output

    We create a plain FusedMoEFactory layer with the same weights and real-expert-only
    router logits, compute the zero expert output via the ZeroExpertRouter, and
    verify the sum matches the FusedMoEFactory output.
    """
    layer, vllm_config = zero_expert_moe
    num_experts = 4
    zero_expert_num = 1
    total_experts = num_experts + zero_expert_num

    hidden_states = torch.randn(
        num_tokens,
        layer.routed_experts.hidden_size,
        dtype=torch.bfloat16,
        device="cuda",
    )
    router_logits = torch.randn(
        num_tokens, total_experts, dtype=torch.float32, device="cuda"
    )

    with torch.no_grad():
        for param in layer.parameters():
            if param.dtype.is_floating_point:
                param.normal_(0, 0.01)

    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
        get_forward_context().all_moe_layers = None

        # Create a plain FusedMoEFactory layer with the same config but no zero
        # experts. Use a separate prefix to avoid collision.
        plain_layer = FusedMoEFactory(
            num_experts=num_experts,
            top_k=layer.routed_experts.top_k,
            hidden_size=layer.routed_experts.hidden_size,
            intermediate_size=layer.routed_experts.intermediate_size_per_partition,
            params_dtype=torch.bfloat16,
            prefix="test_zero_expert_moe_plain",
            renormalize=False,
            scoring_func="softmax",
            e_score_correction_bias=layer.routed_experts.e_score_correction_bias,
        ).cuda()

        # Share weights from the zero expert layer, which are already processed.
        plain_layer._quant_method.process_weights_after_loading(
            plain_layer.routed_experts
        )
        plain_layer.routed_experts.w13_weight.data.copy_(
            layer.routed_experts.w13_weight.data
        )
        plain_layer.routed_experts.w2_weight.data.copy_(
            layer.routed_experts.w2_weight.data
        )

        # Compute routing via the ZeroExpertRouter. This produces masked
        # topk_weights/topk_ids (zero expert entries have weight=0, id=0)
        # and stores zero_expert_output as a side effect.
        topk_weights, topk_ids = layer.router.select_experts(
            hidden_states, router_logits
        )
        zero_output = layer.router.zero_expert_output

        # Compute real expert output using the plain layer with the masked
        # routing from the ZeroExpertRouter.
        real_output = plain_layer._quant_method.apply(
            layer=plain_layer.routed_experts,
            x=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )

        # Get the combined output from the zero expert layer.
        full_output = layer.forward(hidden_states, router_logits)

    assert zero_output is not None, "Zero expert output should not be None"
    assert not torch.isnan(real_output).any(), "Real expert output has NaN"
    assert not torch.isnan(zero_output).any(), "Zero expert output has NaN"
    assert not torch.isnan(full_output).any(), "Full output has NaN"

    expected = real_output + zero_output
    torch.testing.assert_close(
        full_output,
        expected,
        atol=4e-3,
        rtol=4e-3,
        msg="FusedMoEFactory output should equal plain FusedMoEFactory output "
        "plus zero expert contribution",
    )


@pytest.mark.parametrize("num_tokens", [1, 32])
def test_zero_expert_moe_zero_expert_is_identity(zero_expert_moe, num_tokens):
    """Validate zero expert identity behavior.

    When routing strongly favors the zero expert, its contribution should
    be a scaled version of hidden_states (identity operation). We verify
    this by manually computing the expected zero expert output from the
    routing weights and comparing against what the router produces.
    """
    layer, vllm_config = zero_expert_moe
    num_experts = 4
    zero_expert_num = 1
    total_experts = num_experts + zero_expert_num

    hidden_states = torch.randn(
        num_tokens,
        layer.routed_experts.hidden_size,
        dtype=torch.bfloat16,
        device="cuda",
    )
    # Strongly bias toward the zero expert (index 4).
    router_logits = torch.full(
        (num_tokens, total_experts), -10.0, dtype=torch.float32, device="cuda"
    )
    router_logits[:, num_experts] = 10.0  # zero expert gets high logit

    with torch.no_grad():
        for param in layer.parameters():
            if param.dtype.is_floating_point:
                param.normal_(0, 0.01)

    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
        get_forward_context().all_moe_layers = None

        # Run routing to get topk_weights/topk_ids before masking.
        from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
            fused_topk_bias,
        )

        topk_weights, topk_ids = fused_topk_bias(
            hidden_states=hidden_states,
            gating_output=router_logits,
            e_score_correction_bias=layer.router.e_score_correction_bias.data,
            topk=layer.routed_experts.top_k,
            renormalize=layer.router.renormalize,
            scoring_func=layer.router.scoring_func,
        )

        # Manually compute expected zero expert identity output:
        # For each token, sum routing weights assigned to zero expert slots,
        # then multiply by hidden_states.
        zero_mask = topk_ids >= num_experts
        zero_weight_per_token = (topk_weights * zero_mask.float()).sum(
            dim=-1, keepdim=True
        )
        expected_zero_output = (hidden_states.float() * zero_weight_per_token).to(
            hidden_states.dtype
        )

        # Run routing directly to trigger zero expert computation
        # without going through the runner (which consumes the output).
        layer.router.select_experts(hidden_states, router_logits)
        actual_zero_output = layer.router.zero_expert_output

    assert actual_zero_output is not None
    assert zero_mask.any(), (
        "With high zero expert logit, at least some slots should route "
        "to the zero expert"
    )

    torch.testing.assert_close(
        actual_zero_output,
        expected_zero_output,
        atol=1e-3,
        rtol=1e-3,
        msg="Zero expert identity output should equal "
        "hidden_states * sum(zero_expert_weights)",
    )


@pytest.mark.parametrize("num_tokens", [1, 32])
def test_zero_expert_slot_keeps_expert_zero(moe_backend, zero_expert_moe, num_tokens):
    """A token routed to real expert 0 and the zero expert gets both outputs."""
    layer, vllm_config = zero_expert_moe
    experts = layer.routed_experts

    hidden_states = torch.randn(
        num_tokens, experts.hidden_size, dtype=torch.bfloat16, device="cuda"
    )
    # Expert 0 ranks first and the zero expert (index 4) second.
    router_logits = torch.full((num_tokens, 5), -20.0, device="cuda")
    router_logits[:, 0] = 1.0
    router_logits[:, 4] = 0.0
    weights = router_logits[:, [0, 4]].softmax(-1)
    only_expert_zero = torch.tensor([1.0, 0.0], device="cuda")
    topk_ids = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")

    with torch.no_grad():
        experts.w13_weight.normal_(0, 0.1)
        experts.w2_weight.normal_(0, 0.1)

    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
        get_forward_context().all_moe_layers = None
        real_output = layer._quant_method.apply(
            layer=experts,
            x=hidden_states,
            topk_weights=weights * only_expert_zero,
            topk_ids=topk_ids.repeat(num_tokens, 1),
            shared_experts=None,
            shared_experts_input=None,
        ).clone()
        output = layer.forward(hidden_states, router_logits)

    expected = real_output.float() + weights[:, 1:] * hidden_states.float()
    torch.testing.assert_close(output.float(), expected, atol=0.05, rtol=0.02)
