# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for H-Net config, paged SWA cache pool, and fused Triton kernels."""

import pytest
import torch

from vllm.models.hnet.configs import HNetConfig
from vllm.models.hnet.ops import (
    ema_scan_slice,
    fused_cosine_router_step,
    fused_ema_dechunk_step,
    fused_fp32_res_rmsnorm,
)
from vllm.models.hnet.swa_pool import PagedSWACachePool

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for H-Net Triton kernels"
)


def test_hnet_config_1stage_and_2stage_parsing() -> None:
    cfg1 = HNetConfig(arch_layout=["m4", ["T24"], "m4"], d_model=[1024, 2048])
    assert cfg1.model_type == "hnet"
    assert cfg1.num_stages == 1
    assert cfg1.num_hidden_layers == 24
    assert cfg1.hidden_size == 2048

    cfg2 = HNetConfig(
        arch_layout=["m4", ["T1m4", ["T27"], "m4T1"], "m4"],
        d_model=[1024, 1536, 2048],
        attn_cfg={"num_heads": [16, 12, 16], "rotary_emb_dim": [32, 64, 64]},
    )
    assert cfg2.num_stages == 2
    assert cfg2.num_hidden_layers == 27
    assert cfg2.hidden_size == 2048


def test_paged_swa_cache_pool_allocate_trim_and_free() -> None:
    device = torch.device("cuda")
    pool = PagedSWACachePool(
        max_slots=8,
        ring_cap=64,
        num_heads=4,
        head_dim=32,
        device=device,
        dtype=torch.bfloat16,
        block_size=16,
        max_model_len=256,
    )
    assert pool.used_blocks == 0
    pool.ensure_capacity(slot_id=0, required_entries=40)
    assert pool.used_blocks == 3  # ceil(40 / 16)
    pool.trim_to(slot_id=0, exact_entries=12)
    assert pool.used_blocks == 1  # ceil(12 / 16)
    pool.ensure_capacity_batch(slot_ids=[0, 1], extra_steps=20)
    assert pool.used_blocks >= 4
    pool.free_slot(0)
    pool.free_slot(1)
    assert pool.used_blocks == 0


def test_fused_cosine_router_step_and_ema_dechunk_parity() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    d_model = 64

    h0 = torch.randn((2, d_model), device=device, dtype=torch.bfloat16)
    h1 = (
        -h0.clone()
    )  # opposite direction -> cosine similarity -1 -> p = 1.0 -> boundary
    last_h = torch.zeros((4, d_model), device=device, dtype=torch.bfloat16)
    seen = torch.zeros((4,), device=device, dtype=torch.bool)
    slots = torch.tensor([0, 1], device=device, dtype=torch.int32)

    # First byte always triggers boundary (seen=False -> p=1.0).
    b0, p0 = fused_cosine_router_step(slots, h0, h0, h0, last_h, seen)
    assert b0.tolist() == [True, True]
    torch.testing.assert_close(p0, torch.ones_like(p0), atol=1e-4, rtol=1e-4)
    assert seen[:2].all().item()

    # Second byte with opposite projection triggers boundary with p=1.0.
    b1, p1 = fused_cosine_router_step(slots, h1, h0, h1, last_h, seen)
    assert b1.tolist() == [True, True]
    torch.testing.assert_close(p1, torch.ones_like(p1), atol=1e-3, rtol=1e-3)

    # EMA scan slice vs step-by-step fused EMA dechunk parity.
    seq_len = 6
    b_mask = torch.tensor([True, False, True, False, False, True], device=device)
    p_vec = torch.tensor([1.0, 0.2, 0.7, 0.1, 0.3, 0.8], device=device)
    new_vals = torch.randn((3, d_model), device=device, dtype=torch.bfloat16)

    ema_scan_pool = torch.zeros((2, d_model), device=device, dtype=torch.bfloat16)
    scan_out = ema_scan_slice(new_vals, b_mask, p_vec, ema_scan_pool, slot_id=0)

    ema_step_pool = torch.zeros((2, d_model), device=device, dtype=torch.bfloat16)
    s0 = torch.tensor([0], device=device, dtype=torch.int32)
    chunk_i = 0
    step_outs = []
    for t in range(seq_len):
        if bool(b_mask[t].item()):
            prob_t = p_vec[t : t + 1]
            fused_ema_dechunk_step(
                s0,
                new_vals[chunk_i : chunk_i + 1],
                prob_t,
                ema_step_pool,
                prob_is_pool=False,
            )
            chunk_i += 1
        step_outs.append(ema_step_pool[0].clone())
    torch.testing.assert_close(
        torch.stack(step_outs, dim=0), scan_out, atol=2e-2, rtol=2e-2
    )


def test_fused_fp32_res_rmsnorm_matches_reference() -> None:
    torch.manual_seed(11)
    device = torch.device("cuda")
    x = torch.randn((8, 128), device=device, dtype=torch.bfloat16)
    res = torch.randn((8, 128), device=device, dtype=torch.float32)
    w = torch.randn((128,), device=device, dtype=torch.bfloat16)
    eps = 1e-5

    res_in = res.clone()
    out, res_out = fused_fp32_res_rmsnorm(x, res_in, w, eps, store_residual=True)
    ref_res = res + x.float()
    ref_out = (
        ref_res
        * torch.rsqrt(ref_res.pow(2).mean(dim=-1, keepdim=True) + eps)
        * w.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(res_out, ref_res, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
