# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 (Hopper / H200) Ergo 8-GPU NVLink multicast and SymmMem collective tests."""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.platforms import current_platform

TP, E, TOP_K, H = 8, 256, 8, 8192

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(90)
    or torch.accelerator.device_count() < TP,
    reason="needs 8 SM90 GPUs with NVLink multicast",
)


def _reference_finalize_residual_norm(
    routed_sum: torch.Tensor,
    shared_sum: torch.Tensor,
    expert_scale: torch.Tensor,
    shared_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    residual: torch.Tensor,
    post_w: torch.Tensor,
    branch_coeff: torch.Tensor,
    res_coeff: torch.Tensor,
    next_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference FP32 post-expert RMSNorm + weighted sum + residual_norm."""
    t = shared_sum.shape[0]
    acc = torch.zeros(t, H, device=shared_sum.device, dtype=torch.float32)
    for k in range(TOP_K):
        x = routed_sum[:, k, :].float()
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        w = topk_weights[:, k].float().unsqueeze(-1)
        eid = topk_ids[:, k].clamp(min=0)
        sc = expert_scale[eid].float()
        valid = (topk_ids[:, k] >= 0).float().unsqueeze(-1)
        acc = acc + valid * w * sc * (x * rms)
    sh = shared_sum.float()
    sh_rms = torch.rsqrt(sh.pow(2).mean(-1, keepdim=True) + eps)
    acc = acc + shared_scale.float().unsqueeze(0) * (sh * sh_rms)

    branch_bf16 = acc.to(torch.bfloat16).float()
    post_rms = torch.rsqrt(branch_bf16.pow(2).mean(-1, keepdim=True) + eps)
    branch_norm = (branch_bf16 * post_rms) * post_w.float()
    new_res = residual.float() * res_coeff.float() + branch_norm * branch_coeff.float()
    next_rms = torch.rsqrt(new_res.pow(2).mean(-1, keepdim=True) + eps)
    next_in = ((new_res * next_rms) * next_w.float()).to(torch.bfloat16)
    return new_res, next_in


def _rank_entry(rank: int, store: str, num_tokens: int, mode: str):
    if mode == "mcast":
        os.environ["ERGO_TP8_MCAST_FINALIZE"] = "1"
        os.environ["ERGO_TP8_MCAST_MIN_T"] = "1"
        os.environ["ERGO_TP8_MCAST_FUSE_K23"] = "1"
        os.environ["ERGO_TP8_SYM_FUSED_TAIL"] = "0"
    else:
        os.environ["ERGO_TP8_MCAST_FINALIZE"] = "0"
        os.environ["ERGO_TP8_SYM_FUSED_TAIL"] = "1"
    torch.accelerator.set_device_index(rank)
    dev = torch.device("cuda", rank)
    init_distributed_environment(
        world_size=TP,
        rank=rank,
        distributed_init_method=f"file://{store}",
        local_rank=rank,
        backend="nccl",
    )
    initialize_model_parallel(tensor_model_parallel_size=TP)
    try:
        from vllm.models.ergo.nvidia.ops.sm90.tp8_mcast_finalize import (
            prepare_sm90_tp8_mcast_finalize,
            try_tp8_mcast_finalize_residual_norm,
            try_tp8_sym_fused_tail,
        )

        if not prepare_sm90_tp8_mcast_finalize():
            pytest.skip("SM90 TP8 collective backend unavailable on this fabric")

        torch.manual_seed(100 + rank)
        routed_part = (
            torch.randn(num_tokens * TOP_K, H, device=dev, dtype=torch.bfloat16) * 0.1
        )
        shared_part = torch.randn(num_tokens, H, device=dev, dtype=torch.bfloat16) * 0.1

        torch.manual_seed(999)
        expert_scale = torch.rand(E, H, device=dev, dtype=torch.float32) + 0.5
        shared_scale = torch.rand(H, device=dev, dtype=torch.float32) + 0.5
        topk_weights = torch.softmax(
            torch.randn(num_tokens, TOP_K, device=dev, dtype=torch.float32), dim=-1
        )
        topk_ids = torch.randint(
            0, E, (num_tokens, TOP_K), device=dev, dtype=torch.int32
        )
        residual = torch.randn(num_tokens, H, device=dev, dtype=torch.float32)
        post_w = torch.randn(H, device=dev, dtype=torch.float32) * 0.1 + 1.0
        branch_coeff = torch.tensor(0.5, device=dev, dtype=torch.float32)
        res_coeff = torch.tensor(1.0, device=dev, dtype=torch.float32)
        next_w = torch.randn(H, device=dev, dtype=torch.float32) * 0.1 + 1.0
        eps = 1e-6

        routed_ref = routed_part.view(num_tokens, TOP_K, H).clone()
        shared_ref = shared_part.clone()
        dist.all_reduce(routed_ref)
        dist.all_reduce(shared_ref)
        ref_res, ref_next = _reference_finalize_residual_norm(
            routed_ref,
            shared_ref,
            expert_scale,
            shared_scale,
            topk_weights,
            topk_ids,
            residual.clone(),
            post_w,
            branch_coeff,
            res_coeff,
            next_w,
            eps,
        )

        res_in = residual.clone()
        if mode == "mcast":
            out = try_tp8_mcast_finalize_residual_norm(
                routed_part,
                None,
                shared_part,
                expert_scale,
                shared_scale,
                topk_weights,
                topk_ids,
                res_in,
                post_w,
                branch_coeff,
                res_coeff,
                next_w,
                eps,
            )
        else:
            packed = (
                torch.cat([routed_ref, shared_ref.unsqueeze(1)], dim=1)
                .contiguous()
                .view(-1)
            )
            out = try_tp8_sym_fused_tail(
                packed,
                expert_scale,
                shared_scale,
                topk_weights,
                topk_ids,
                res_in,
                post_w,
                branch_coeff,
                res_coeff,
                next_w,
                eps,
                num_tokens,
            )
        assert out is not None
        got_res, got_next = out
        torch.testing.assert_close(got_res, ref_res, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(got_next, ref_next, atol=3e-2, rtol=3e-2)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("mode", ["mcast", "sym_tail"])
@pytest.mark.parametrize("num_tokens", [9, 18, 36])
def test_sm90_tp8_finalize_matches_reference(mode: str, num_tokens: int):
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.spawn(
            _rank_entry, args=(f"{tmp}/store", num_tokens, mode), nprocs=TP
        )
