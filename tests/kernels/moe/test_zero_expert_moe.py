# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FusedMoEFactory with zero experts.

Verifies that:
- The ZeroExpertRouter is properly created and used as the layer router.
- A forward pass through FusedMoEFactory with zero experts produces correct output.
- The output decomposes correctly into real expert + zero expert contributions.

Note: tests generated with Claude.
"""

from unittest.mock import patch

import pytest
import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import get_forward_context, set_forward_context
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
    # hidden_size must be >= 256 for the zero expert identity kernel to
    # produce output (its BLOCK_SIZE=256 causes grid=0 when hidden_dim<256).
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


@pytest.mark.parametrize("zero_expert_type", ["identity"])
def test_zero_experts_compute_triton_initializes_scales(zero_expert_type):
    """The supported zero-expert type must bind zero_expert_scales.

    The identity kernel is stubbed out so the dispatch logic runs on CPU
    without a GPU. Regression for the UnboundLocalError crash: the scales
    were only bound inside the "identity" branch. Fresh tensors per case
    because the function mutates its inputs in place.
    """
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        zero_experts_compute_triton,
    )

    num_experts = 4
    top_k = 2
    captured = []

    class _StubKernel:
        """Emulate a triton.jit kernel, which is launched via
        kernel[grid](args...): the stub must therefore be subscriptable,
        and the launcher receives the kernel args without the grid."""

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                captured.append(args)
                return None

            return _launch

    def _run(idx, scales):
        captured.clear()
        with patch(
            "vllm.model_executor.layers.fused_moe.fused_moe.compute_identity_kernel",
            _StubKernel(),
        ):
            zero_experts_compute_triton(idx, scales, num_experts, zero_expert_type, hs)
        assert len(captured) == 1
        return captured[0][2]

    hs = torch.randn(8, 16)

    # All slots routed to zero experts (id >= num_experts): the router
    # scales must pass through unchanged.
    idx = torch.full((8, top_k), num_experts, dtype=torch.int64)
    scales = torch.rand(8, top_k)
    expected = scales.clone()  # snapshot: the call mutates scales in place
    passed = _run(idx, scales)
    assert torch.equal(passed, expected)

    # Mixed slots: the (0, 0) slot is a normal expert whose contribution
    # already went through the regular MoE path, so its scale must be
    # zeroed to avoid double-counting by the identity kernel.
    idx2 = torch.full((8, top_k), num_experts, dtype=torch.int64)
    idx2[0, 0] = 0
    scales2 = torch.rand(8, top_k)
    expected2 = scales2.clone()  # snapshot: the call mutates in place
    passed = _run(idx2, scales2)
    assert passed[0, 0] == 0
    assert torch.equal(passed[1:], expected2[1:])


@pytest.mark.parametrize("zero_expert_type", ["zero", "half", "drop"])
def test_zero_expert_router_rejects_unsupported_type(zero_expert_type):
    """An unsupported zero_expert_type must fail while the model loads.

    Only "identity" is supported; "zero"/"half" are not documented anywhere
    in vLLM and any other value (e.g. "drop") must not silently fall back to
    the identity behavior.
    """
    with pytest.raises(ValueError, match="Unsupported zero_expert_type"):
        ZeroExpertRouter(
            top_k=2,
            global_num_experts=6,
            e_score_correction_bias=torch.zeros(6),
            num_logical_experts=4,
            zero_expert_type=zero_expert_type,
        )
