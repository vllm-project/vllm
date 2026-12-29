# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical parity tests for the int4 W4A16 (has_zp) group-aligned fast path
in fused_moe_kernel_gptq_awq."""

from __future__ import annotations

import pytest
import torch

from vllm.model_executor.layers.fused_moe.fused_moe import (
    fused_moe_kernel_gptq_awq,
    get_default_config,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


def _ref_awq_moe(
    a: torch.Tensor,
    b_u8: torch.Tensor,
    scales: torch.Tensor,
    zp_u8: torch.Tensor,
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
    z_lo = (zp_u8 & 0xF).to(torch.float32)
    z_hi = ((zp_u8 >> 4) & 0xF).to(torch.float32)
    zp = torch.stack([z_lo, z_hi], dim=2).reshape(e, n, k // group_size)
    sc = scales.to(torch.float32)
    w_deq = (
        w_q.reshape(e, n, k // group_size, group_size) - zp.unsqueeze(-1)
    ) * sc.unsqueeze(-1)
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
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("m", "n", "k", "group_size", "block_m", "block_n", "mul_routed_weight"),
    [
        (1, 128, 256, 64, 16, 128, False),
        (16, 192, 256, 128, 16, 256, True),
        (32, 192, 256, 128, 32, 128, True),
    ],
)
def test_awq_fused_moe_group_aligned_fast_path(
    dtype: torch.dtype,
    m: int,
    n: int,
    k: int,
    group_size: int,
    block_m: int,
    block_n: int,
    mul_routed_weight: bool,
) -> None:
    torch.manual_seed(0)
    num_experts, topk = 4, 2
    device = "cuda"

    a = torch.randn((m, k), device=device, dtype=dtype) * 0.25
    b_u8 = torch.randint(
        0, 256, (num_experts, n, k // 2), device=device, dtype=torch.uint8
    )
    scales = (
        torch.rand((num_experts, n, k // group_size), device=device, dtype=dtype) + 0.1
    ) * 0.1
    zp_u8 = torch.randint(
        0, 256, (num_experts, n // 2, k // group_size), device=device, dtype=torch.uint8
    )
    topk_ids = torch.randint(
        0, num_experts, (m, topk), device=device, dtype=torch.int32
    )
    topk_weights = torch.softmax(
        torch.randn((m, topk), device=device, dtype=torch.float32), dim=-1
    )

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, block_m, num_experts
    )
    c_out = torch.empty((m, topk, n), device=device, dtype=dtype)
    grid = lambda META: (
        triton.cdiv(sorted_token_ids.shape[0], META["BLOCK_SIZE_M"])
        * triton.cdiv(n, META["BLOCK_SIZE_N"]),
    )
    compute_type = tl.float16 if dtype == torch.float16 else tl.bfloat16

    fused_moe_kernel_gptq_awq[grid](
        a,
        b_u8,
        c_out,
        scales,
        zp_u8,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        n,
        k,
        sorted_token_ids.shape[0],
        m * topk,
        a.stride(0),
        a.stride(1),
        b_u8.stride(0),
        b_u8.stride(2),
        b_u8.stride(1),
        c_out.stride(1),
        c_out.stride(2),
        scales.stride(0),
        scales.stride(2),
        scales.stride(1),
        zp_u8.stride(0),
        zp_u8.stride(2),
        zp_u8.stride(1),
        block_k_diviable=(k % group_size == 0),
        group_size=group_size,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=group_size,
        GROUP_SIZE_M=1,
        SPLIT_K=1,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=topk,
        compute_type=compute_type,
        has_zp=True,
        use_int4_w4a16=True,
        use_int8_w8a16=False,
        USE_RDNA_AWQ_FAST_PATH=True,
        USE_A32=(block_m >= 32 and a.stride(0) % 2 == 0),
        num_warps=4,
        num_stages=1,
    )

    ref = _ref_awq_moe(
        a, b_u8, scales, zp_u8, topk_ids, topk_weights, group_size, mul_routed_weight
    )
    tol = 2e-2 if dtype == torch.float16 else 5e-2
    torch.testing.assert_close(c_out, ref, atol=tol, rtol=tol)


def test_get_default_config_int4_w4a16_rocm_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.platforms.rocm as rocm_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)

    # Symmetric int4 (has_zp=False) must NOT receive the AWQ fast-path tiles.
    monkeypatch.setattr(rocm_platform, "on_gfx12x", lambda: True)
    monkeypatch.setattr(rocm_platform, "on_gfx1100", lambda: False)
    cfg_sym = get_default_config(
        M=64,
        E=8,
        N=192,
        K=256,
        topk=2,
        dtype="int4_w4a16",
        block_shape=[0, 128],
        has_zp=False,
    )
    assert "BLOCK_SIZE_K" not in cfg_sym
    assert "BLOCK_SIZE_N" not in cfg_sym

    # Asymmetric int4 (has_zp=True) on gfx1100.
    monkeypatch.setattr(rocm_platform, "on_gfx12x", lambda: False)
    monkeypatch.setattr(rocm_platform, "on_gfx1100", lambda: True)
    cfg_m16 = get_default_config(
        M=16,
        E=8,
        N=192,
        K=256,
        topk=2,
        dtype="int4_w4a16",
        block_shape=[0, 128],
        has_zp=True,
    )
    assert cfg_m16["BLOCK_SIZE_M"] == 16
    assert cfg_m16["BLOCK_SIZE_N"] == 64
    assert cfg_m16["BLOCK_SIZE_K"] == 128
    assert cfg_m16["num_warps"] == 4
    assert cfg_m16["num_stages"] == 1
    # gfx11 keeps 16-row tiles, and the generic tiles from M=2048.
    for m, block_n in ((32, 64), (512, 128)):
        cfg = get_default_config(
            M=m,
            E=8,
            N=192,
            K=256,
            topk=2,
            dtype="int4_w4a16",
            block_shape=[0, 128],
            has_zp=True,
        )
        assert cfg["BLOCK_SIZE_M"] == 16
        assert cfg["BLOCK_SIZE_N"] == block_n
        assert cfg["BLOCK_SIZE_K"] == 128

    cfg_m2048 = get_default_config(
        M=2048,
        E=8,
        N=192,
        K=256,
        topk=2,
        dtype="int4_w4a16",
        block_shape=[0, 128],
        has_zp=True,
    )
    assert cfg_m2048 == {"BLOCK_SIZE_M": 64, "GROUP_SIZE_M": 1, "SPLIT_K": 1}

    cfg_indivisible = get_default_config(
        M=32,
        E=8,
        N=192,
        K=192,
        topk=2,
        dtype="int4_w4a16",
        block_shape=[0, 128],
        has_zp=True,
    )
    assert "BLOCK_SIZE_K" not in cfg_indivisible

    # Group size 32 keeps the generic tiles.
    cfg_g32 = get_default_config(
        M=32,
        E=8,
        N=192,
        K=256,
        topk=2,
        dtype="int4_w4a16",
        block_shape=[0, 32],
        has_zp=True,
    )
    assert "BLOCK_SIZE_K" not in cfg_g32

    # Asymmetric int4 (has_zp=True) on gfx12x.
    monkeypatch.setattr(rocm_platform, "on_gfx12x", lambda: True)
    monkeypatch.setattr(rocm_platform, "on_gfx1100", lambda: False)
    cfg_g12_small = get_default_config(
        M=16,
        E=8,
        N=192,
        K=256,
        topk=2,
        dtype="int4_w4a16",
        block_shape=[0, 128],
        has_zp=True,
    )
    assert cfg_g12_small["BLOCK_SIZE_N"] == 128
    assert cfg_g12_small["BLOCK_SIZE_K"] == 128
    assert cfg_g12_small["num_stages"] == 1

    cfg_g12_mid = get_default_config(
        M=64,
        E=8,
        N=192,
        K=256,
        topk=2,
        dtype="int4_w4a16",
        block_shape=[0, 128],
        has_zp=True,
    )
    assert cfg_g12_mid["BLOCK_SIZE_M"] == 16
    assert cfg_g12_mid["BLOCK_SIZE_N"] == 256
    assert cfg_g12_mid["BLOCK_SIZE_K"] == 128

    cfg_g12_large = get_default_config(
        M=2048,
        E=8,
        N=192,
        K=256,
        topk=2,
        dtype="int4_w4a16",
        block_shape=[0, 128],
        has_zp=True,
    )
    assert cfg_g12_large["BLOCK_SIZE_M"] == 32
    assert cfg_g12_large["BLOCK_SIZE_N"] == 128
    assert cfg_g12_large["num_stages"] == 2


def test_invoke_wna16_wires_rdna_awq_fast_path_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify invoke_fused_moe_wna16_triton_kernel computes USE_RDNA_AWQ_FAST_PATH
    and USE_A32 correctly on RDNA vs non-RDNA platforms."""
    import vllm.model_executor.layers.fused_moe.fused_moe as fm_mod
    import vllm.platforms.rocm as rocm_platform

    captured: list[dict] = []

    class _FakeKernel:
        def __getitem__(self, _grid):
            def _launch(*args, **kwargs):
                captured.append(kwargs)

            return _launch

    monkeypatch.setattr(fm_mod, "fused_moe_kernel_gptq_awq", _FakeKernel())
    monkeypatch.setattr(fm_mod, "resolve_moe_use_td", lambda: False)
    monkeypatch.setattr(fm_mod, "moe_use_td_hw_supported", lambda: False)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(rocm_platform, "on_gfx12x", lambda: True)
    monkeypatch.setattr(rocm_platform, "on_gfx1100", lambda: False)

    m, n, k, e, topk, gs = 32, 192, 256, 4, 2, 128
    a = torch.zeros((m, k), dtype=torch.bfloat16)
    b = torch.zeros((e, n, k // 2), dtype=torch.uint8)
    c = torch.zeros((m, topk, n), dtype=torch.bfloat16)
    s = torch.ones((e, n, k // gs), dtype=torch.bfloat16)
    zp = torch.zeros((e, n // 2, k // gs), dtype=torch.uint8)
    w = torch.ones((m, topk), dtype=torch.float32)
    sids = torch.zeros((64,), dtype=torch.int32)
    eids = torch.zeros((2,), dtype=torch.int32)
    ntpp = torch.tensor([64], dtype=torch.int32)

    def launch_flags(block_m: int, group_size: int = gs) -> tuple[bool, bool]:
        fm_mod.invoke_fused_moe_wna16_triton_kernel(
            a,
            b,
            c,
            s,
            zp,
            w,
            sids,
            eids,
            ntpp,
            mul_routed_weight=True,
            top_k=topk,
            config={
                "BLOCK_SIZE_M": block_m,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
            },
            compute_type=tl.bfloat16,
            use_int8_w8a16=False,
            use_int4_w4a16=True,
            block_shape=[0, group_size],
        )
        return captured[-1]["USE_RDNA_AWQ_FAST_PATH"], captured[-1]["USE_A32"]

    assert launch_flags(32) == (True, True)
    assert launch_flags(32, group_size=32) == (False, False)

    # gfx1100 takes the fast path with 16-row tiles only.
    monkeypatch.setattr(rocm_platform, "on_gfx12x", lambda: False)
    monkeypatch.setattr(rocm_platform, "on_gfx1100", lambda: True)
    assert launch_flags(16) == (True, False)
    assert launch_flags(32) == (False, False)

    # Other platforms (CDNA, CUDA, other gfx11 parts) keep the generic path.
    monkeypatch.setattr(rocm_platform, "on_gfx1100", lambda: False)
    monkeypatch.setattr(rocm_platform, "on_gfx11", lambda: True)
    assert launch_flags(16) == (False, False)
