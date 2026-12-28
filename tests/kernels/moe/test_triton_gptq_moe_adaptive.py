# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical parity and dispatch tests for fused_moe_kernel_gptq_int4_adaptive."""

from __future__ import annotations

import pytest
import torch

from vllm.model_executor.layers.fused_moe.fused_moe import (
    invoke_fused_moe_wna16_triton_kernel,
)
from vllm.model_executor.layers.fused_moe.gfx12x_int4_moe import (
    fused_moe_kernel_gptq_int4_adaptive,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


def _ref_sym_gptq_moe(
    a: torch.Tensor,
    b_u8: torch.Tensor,
    scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    group_size: int,
    mul_routed_weight: bool,
) -> torch.Tensor:
    m, k = a.shape
    e, n, _ = b_u8.shape
    topk = topk_ids.shape[1]
    lo = (b_u8 & 0xF).to(torch.float32)
    hi = ((b_u8 >> 4) & 0xF).to(torch.float32)
    w_q = torch.stack([lo, hi], dim=-1).reshape(e, n, k)
    sc = scales.to(torch.float32)
    w_deq = (w_q.reshape(e, n, k // group_size, group_size) - 8.0) * sc.unsqueeze(-1)
    w_deq = w_deq.reshape(e, n, k)
    out = torch.zeros((m, topk, n), dtype=torch.float32, device=a.device)
    for row in range(m):
        for t in range(topk):
            expert = int(topk_ids[row, t].item())
            y = a[row].float() @ w_deq[expert].t()
            if mul_routed_weight:
                y = y * topk_weights[row, t].float()
            out[row, t] = y
    return out.to(a.dtype)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Requires CUDA or ROCm GPU",
)
@pytest.mark.parametrize(
    (
        "m",
        "n",
        "k",
        "group_size",
        "block_m",
        "block_n",
        "block_k",
        "mul_routed_weight",
        "skewed",
    ),
    [
        (1, 128, 256, 64, 16, 64, 64, False, False),
        (16, 192, 512, 128, 32, 64, 128, True, False),
        (32, 192, 512, 128, 64, 128, 128, True, False),
        (64, 256, 512, 128, 64, 128, 256, False, False),
        (8, 256, 1024, 128, 32, 64, 256, True, False),
        # Dense skewed routing: forces > BLOCK_SIZE_M/2 valid rows to exercise
        # the full-height 64-row tile and its split-K loop.
        (80, 192, 512, 128, 64, 128, 128, True, True),
    ],
)
def test_gptq_int4_adaptive_moe_parity(
    m: int,
    n: int,
    k: int,
    group_size: int,
    block_m: int,
    block_n: int,
    block_k: int,
    mul_routed_weight: bool,
    skewed: bool,
) -> None:
    torch.manual_seed(0)
    num_experts, topk = 8, 2
    device = "cuda"

    a = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.25
    b_u8 = torch.randint(
        0, 256, (num_experts, n, k // 2), device=device, dtype=torch.uint8
    )
    b32 = b_u8.view(torch.int32)
    scales = (
        torch.rand(
            (num_experts, n, k // group_size), device=device, dtype=torch.bfloat16
        )
        + 0.1
    ) * 0.1
    topk_ids = torch.randint(
        0, num_experts, (m, topk), device=device, dtype=torch.int32
    )
    if skewed:
        topk_ids[:, 0] = 0
    topk_weights = torch.softmax(
        torch.randn((m, topk), device=device, dtype=torch.float32), dim=-1
    )

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, block_m, num_experts
    )
    c_out = torch.empty((m, topk, n), device=device, dtype=torch.bfloat16)
    grid = (triton.cdiv(sorted_token_ids.shape[0], block_m) * triton.cdiv(n, block_n),)

    fused_moe_kernel_gptq_int4_adaptive[grid](
        a,
        b32,
        c_out,
        scales,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        n,
        k,
        m * topk,
        a.stride(0),
        a.stride(1),
        b32.stride(0),
        b32.stride(1),
        c_out.stride(1),
        c_out.stride(2),
        scales.stride(0),
        scales.stride(2),
        scales.stride(1),
        group_size=group_size,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=topk,
        compute_type=tl.bfloat16,
        num_warps=4,
        num_stages=1,
    )

    ref = _ref_sym_gptq_moe(
        a, b_u8, scales, topk_ids, topk_weights, group_size, mul_routed_weight
    )
    torch.testing.assert_close(c_out, ref, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="Requires ROCm GPU",
)
def test_invoke_wna16_dispatches_adaptive_on_gfx12x(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.model_executor.layers.fused_moe.gfx12x_int4_moe as moe_mod
    import vllm.platforms.rocm as rocm_plat

    monkeypatch.setattr(rocm_plat, "on_gfx12x", lambda: True)

    kernel = moe_mod.fused_moe_kernel_gptq_int4_adaptive
    launched_tiles: list[tuple[int, int]] = []

    class Spy:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launched_tiles.append((kwargs["BLOCK_SIZE_N"], kwargs["BLOCK_SIZE_K"]))
                return kernel[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(moe_mod, "fused_moe_kernel_gptq_int4_adaptive", Spy())

    torch.manual_seed(1)
    m, n, k, num_experts, topk, gs = 16, 192, 1024, 8, 2, 128
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b_u8 = torch.randint(
        0, 256, (num_experts, n, k // 2), device="cuda", dtype=torch.uint8
    )
    scales = (
        torch.rand((num_experts, n, k // gs), device="cuda", dtype=torch.bfloat16) + 0.1
    ) * 0.1
    topk_ids = torch.randint(
        0, num_experts, (m, topk), device="cuda", dtype=torch.int32
    )
    topk_weights = torch.softmax(
        torch.randn((m, topk), device="cuda", dtype=torch.float32), dim=-1
    )
    sids, eids, ntpp = moe_align_block_size(topk_ids, 32, num_experts)

    # 1a. Decode-sized batch (rows_per_expert = 4*2/8 = 1.0 < 4) exercises
    # the narrow ad_bn=64 and deep ad_bk=256 decode branch.
    m_dec = 4
    a_dec = torch.randn((m_dec, k), device="cuda", dtype=torch.bfloat16) * 0.25
    topk_ids_dec = torch.randint(
        0, num_experts, (m_dec, topk), device="cuda", dtype=torch.int32
    )
    topk_weights_dec = torch.softmax(
        torch.randn((m_dec, topk), device="cuda", dtype=torch.float32), dim=-1
    )
    sids_dec, eids_dec, ntpp_dec = moe_align_block_size(topk_ids_dec, 16, num_experts)
    c_dec = torch.empty((m_dec, topk, n), device="cuda", dtype=torch.bfloat16)
    invoke_fused_moe_wna16_triton_kernel(
        a_dec,
        b_u8,
        c_dec,
        scales,
        None,
        topk_weights_dec,
        sids_dec,
        eids_dec,
        ntpp_dec,
        mul_routed_weight=True,
        top_k=topk,
        config={"BLOCK_SIZE_M": 16},
        compute_type=tl.bfloat16,
        use_int8_w8a16=False,
        use_int4_w4a16=True,
        block_shape=[0, gs],
    )
    ref_dec = _ref_sym_gptq_moe(
        a_dec, b_u8, scales, topk_ids_dec, topk_weights_dec, gs, True
    )
    torch.testing.assert_close(c_dec, ref_dec, atol=5e-2, rtol=5e-2)
    assert launched_tiles == [(64, 256)]
    launched_tiles.clear()

    # 1b. Default config (no BLOCK_SIZE_N) dispatches to the adaptive kernel.
    c_out = torch.empty((m, topk, n), device="cuda", dtype=torch.bfloat16)
    invoke_fused_moe_wna16_triton_kernel(
        a,
        b_u8,
        c_out,
        scales,
        None,
        topk_weights,
        sids,
        eids,
        ntpp,
        mul_routed_weight=True,
        top_k=topk,
        config={"BLOCK_SIZE_M": 32},
        compute_type=tl.bfloat16,
        use_int8_w8a16=False,
        use_int4_w4a16=True,
        block_shape=[0, gs],
    )
    ref = _ref_sym_gptq_moe(a, b_u8, scales, topk_ids, topk_weights, gs, True)
    torch.testing.assert_close(c_out, ref, atol=5e-2, rtol=5e-2)
    assert launched_tiles == [(128, 128)]
    launched_tiles.clear()

    # 2. Explicit tuned config (BLOCK_SIZE_N set) must bypass the adaptive path.
    c_tuned = torch.empty((m, topk, n), device="cuda", dtype=torch.bfloat16)
    invoke_fused_moe_wna16_triton_kernel(
        a,
        b_u8,
        c_tuned,
        scales,
        None,
        topk_weights,
        sids,
        eids,
        ntpp,
        mul_routed_weight=True,
        top_k=topk,
        config={
            "BLOCK_SIZE_M": 32,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 1,
            "SPLIT_K": 1,
            "num_warps": 4,
            "num_stages": 1,
        },
        compute_type=tl.bfloat16,
        use_int8_w8a16=False,
        use_int4_w4a16=True,
        block_shape=[0, gs],
    )
    assert launched_tiles == []
    torch.testing.assert_close(c_tuned, ref, atol=5e-2, rtol=5e-2)
