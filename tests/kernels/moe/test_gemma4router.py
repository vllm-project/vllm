# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.model_executor.models.gemma4 import (
    gemma4_fused_routing_kernel_triton,
    gemma4_routing_function_torch,
)


def sort_by_id(w, ids):
    order = ids.argsort(dim=-1)
    return w.gather(1, order), ids.gather(1, order)


# Gemma4 MoE Model has context length of 250K
# the minus 1 is to ensure that edge cases are tested
@pytest.mark.parametrize("num_tokens", [1, 2, 2048, 250000])
@pytest.mark.parametrize("num_experts", [128])  # gemma4 moe experts
@pytest.mark.parametrize("topk", [8])  # gemma4 topk
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
def test_gemma4_routing_kernel_triton(
    num_tokens: int,
    num_experts: int,
    topk: int,
    dtype: torch.dtype,
):
    torch.manual_seed(0)

    gating = torch.randn(num_tokens, num_experts, dtype=dtype, device="cuda")
    scales = torch.rand(num_experts, dtype=torch.float32, device="cuda")

    ref_w, ref_ids = gemma4_routing_function_torch(gating, topk, scales)
    tri_w, tri_ids = gemma4_fused_routing_kernel_triton(gating, topk, scales)

    # Sort by expert id — to remove tie-breaking differences
    ref_ws, ref_is = sort_by_id(ref_w, ref_ids)
    tri_ws, tri_is = sort_by_id(tri_w, tri_ids)

    ids_match = (ref_is == tri_is).all().item()
    weights_match = torch.allclose(ref_ws, tri_ws, atol=1e-2, rtol=1e-2)
    all_match = ids_match and weights_match
    max_err = (ref_ws - tri_ws).abs().max().item()
    print(
        f"T={num_tokens:5d} E={num_experts:4d} K={topk} "
        f"{str(dtype).split('.')[-1]:7s} ids={ids_match} max_Δweight={max_err:.2e}"
    )
    if not all_match:
        bad = (ref_is != tri_is).any(dim=-1).nonzero(as_tuple=True)[0]
        if len(bad):
            r = bad[0].item()
            print(
                f"  first bad row {r}: ref_ids={ref_ids[r].tolist()} "
                f"tri_ids={tri_ids[r].tolist()}"
            )
        assert all_match


@pytest.mark.parametrize(
    ("num_tokens", "num_real"), [(1, 0), (16, 9), (24, 17), (512, 500)]
)
def test_gemma4_routing_kernel_triton_skips_padding(num_tokens: int, num_real: int):
    torch.manual_seed(0)
    num_experts, topk = 128, 8
    gating = torch.randn(num_tokens, num_experts, dtype=torch.bfloat16, device="cuda")
    scales = torch.rand(num_experts, dtype=torch.float32, device="cuda")
    # CUDA-graph padding fills the tail of the batch.
    is_padding = torch.arange(num_tokens, device="cuda") >= num_real

    ref_w, ref_ids = gemma4_fused_routing_kernel_triton(gating, topk, scales)
    w, ids = gemma4_fused_routing_kernel_triton(
        gating, topk, scales, is_padding=is_padding
    )

    # Real rows are bit-identical to the unmasked call; padding rows select nothing.
    assert torch.equal(ids[:num_real], ref_ids[:num_real])
    assert torch.equal(w[:num_real], ref_w[:num_real])
    assert (ids[num_real:] == -1).all()
    assert (w[num_real:] == 0).all()


@pytest.mark.parametrize("num_tokens", [1, 37])
@torch.inference_mode()
def test_gemma4_router_shared_norm_matches_independent_norms(num_tokens: int):
    """Sharing `router.norm(residual)` with `pre_feedforward_layernorm_2` under
    native `rms_norm` is bit-identical to evaluating both norms independently."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    from tests.single_rank_group import SingleRankGroup, override_parallel_groups
    from vllm.config import KernelConfig, VllmConfig
    from vllm.config.kernel import IrOpPriorityConfig
    from vllm.config.vllm import set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.models.gemma4 import Gemma4Router

    torch.manual_seed(0)
    cfg = Gemma4TextConfig(hidden_size=2816, num_experts=128, rms_norm_eps=1e-6)
    vllm_cfg = VllmConfig(
        kernel_config=KernelConfig(
            ir_op_priority=IrOpPriorityConfig(rms_norm=["native"])
        )
    )

    with (
        override_parallel_groups(SingleRankGroup()),
        set_current_vllm_config(vllm_cfg),
        vllm_cfg.kernel_config.ir_op_priority.set_priority(),
        torch.device("cuda"),
    ):
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            router = Gemma4Router(cfg, prefix="router")
            pre_ff_ln2 = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            router.scale.copy_(torch.randn_like(router.scale))
            router.proj.weight.copy_(torch.randn_like(router.proj.weight) * 0.02)
            pre_ff_ln2.weight.copy_(torch.randn_like(pre_ff_ln2.weight))

            residual = torch.randn(num_tokens, cfg.hidden_size, dtype=torch.bfloat16)
            expected_logits = router(residual)
            expected_h2 = pre_ff_ln2(residual)

            normed = router.norm(residual)
            actual_h2 = normed * pre_ff_ln2.weight
            actual_logits = router.project_scaled(router.scale_normed(normed))
        finally:
            torch.set_default_dtype(old_dtype)

    assert torch.equal(actual_logits, expected_logits)
    assert torch.equal(actual_h2, expected_h2)
