# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for fused Triton ops in DFlash / DFlash2 Qwen3 drafters."""

from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.platforms import current_platform


def test_dflash2_fused_ops_env_opt_out_guards(monkeypatch):
    from vllm.model_executor.models.qwen3_dflash import (
        DFlashQwen3Attention,
        DFlashQwen3Model,
    )

    attn = DFlashQwen3Attention.__new__(DFlashQwen3Attention)
    model = DFlashQwen3Model.__new__(DFlashQwen3Model)
    q = torch.empty((4, 128), dtype=torch.bfloat16)
    k = torch.empty((4, 128), dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.int64)
    kv = torch.empty((4, 2, 2, 2, 128), dtype=torch.bfloat16)
    slots = torch.arange(4, dtype=torch.int64)

    monkeypatch.setattr(envs, "VLLM_DFLASH2_FUSED_OPS", False)
    assert attn._can_use_fused_qk_norm_rope(q, k, pos) is False
    assert model._try_store_fused_context_kv(kv, pos, slots) is False

    # CPU tensors also cleanly fall back when env var is enabled.
    monkeypatch.setattr(envs, "VLLM_DFLASH2_FUSED_OPS", True)
    assert attn._can_use_fused_qk_norm_rope(q, k, pos) is False
    assert model._try_store_fused_context_kv(kv, pos, slots) is False


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
@pytest.mark.parametrize("rows", [8, 32, 64, 512])
def test_cuda_dflash2_conv_residual_norm_custom_op_matches_unfused(rows: int):
    from vllm import _custom_ops as ops
    from vllm.model_executor.models.qwen3_dflash2 import dflash2_grouped_conv

    torch.manual_seed(42 + rows)
    width, group, taps, query = 6144, 16, 2, 8
    eps = 1e-6
    hidden = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(hidden)
    weight = torch.randn(width, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(taps, width, device="cuda", dtype=torch.bfloat16)
    delta = torch.randn(
        rows, 2, taps, width // group, device="cuda", dtype=torch.bfloat16
    )[:, 1]

    expected = dflash2_grouped_conv(hidden, delta, base, query, group)
    expected_residual = residual.clone()
    ops.fused_add_rms_norm(expected, expected_residual, weight, eps)

    actual_residual = residual.clone()
    actual = torch.ops.vllm.dflash2_conv_residual_norm(
        hidden, delta, base, actual_residual, weight, eps, query, group
    )
    torch.testing.assert_close(actual_residual, expected_residual, rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.015625)

    if rows == 64:
        cg_res = residual.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_out = torch.ops.vllm.dflash2_conv_residual_norm(
                hidden, delta, base, cg_res, weight, eps, query, group
            )
        cg_res.copy_(residual)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(cg_res, expected_residual, rtol=0.0, atol=0.0)
        torch.testing.assert_close(cg_out, actual, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
@pytest.mark.parametrize("rows", [8, 32, 64, 512])
def test_cuda_dflash_qk_norm_rope_custom_op_matches_unfused(rows: int):
    import vllm.model_executor.models.qwen3_dflash  # noqa: F401 - registers custom op
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.rotary_embedding import get_rope

    torch.manual_seed(99 + rows)
    q_heads, kv_heads, head_dim = 48, 8, 128
    q_size, kv_size = q_heads * head_dim, kv_heads * head_dim
    eps = 1e-6

    qkv = torch.randn(rows, q_size + 2 * kv_size, device="cuda", dtype=torch.bfloat16)
    q, k, _ = qkv.split([q_size, kv_size, kv_size], dim=-1)
    positions = torch.randint(0, 4096, (rows,), device="cuda", dtype=torch.int64)

    q_norm = RMSNorm(head_dim, eps=eps).to(device="cuda", dtype=torch.bfloat16)
    k_norm = RMSNorm(head_dim, eps=eps).to(device="cuda", dtype=torch.bfloat16)
    q_norm.weight.data.normal_()
    k_norm.weight.data.normal_()
    rope = get_rope(
        head_dim,
        max_position=8192,
        is_neox_style=True,
        rope_parameters={"rope_theta": 1000000.0},
        dtype=torch.bfloat16,
    ).to(device="cuda")

    ref_q = q_norm(q.view(rows, q_heads, head_dim)).view(rows, q_size)
    ref_k = k_norm(k.view(rows, kv_heads, head_dim)).view(rows, kv_size)
    ref_q, ref_k = rope(positions, ref_q, ref_k)

    got_q, got_k = torch.ops.vllm.dflash_qk_norm_rope(
        q,
        k,
        q_norm.weight,
        k_norm.weight,
        eps,
        positions,
        rope.cos_sin_cache,
        head_dim,
        rope.rotary_dim,
        rope.is_neox_style,
    )
    torch.testing.assert_close(got_q, ref_q, rtol=0.015625, atol=0.015625)
    torch.testing.assert_close(got_k, ref_k, rtol=0.015625, atol=0.015625)

    if rows == 64:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_q, cg_k = torch.ops.vllm.dflash_qk_norm_rope(
                q,
                k,
                q_norm.weight,
                k_norm.weight,
                eps,
                positions,
                rope.cos_sin_cache,
                head_dim,
                rope.rotary_dim,
                rope.is_neox_style,
            )
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(cg_q, got_q, rtol=0.0, atol=0.0)
        torch.testing.assert_close(cg_k, got_k, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8_e4m3"])
def test_cuda_store_context_kv_fused_bf16_and_fp8(kv_cache_dtype: str):
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model

    torch.manual_seed(321)
    num_layers, num_ctx, nkv, hd = 6, 32, 8, 128
    num_blocks, block_size = 16, 16
    eps = 1e-6

    kv = torch.randn(
        num_ctx, num_layers, 2, nkv, hd, device="cuda", dtype=torch.bfloat16
    )
    k_norm_weights = torch.randn(num_layers, hd, device="cuda", dtype=torch.bfloat16)
    positions = torch.randint(0, 4096, (num_ctx,), device="cuda", dtype=torch.int64)
    slots = torch.randperm(num_blocks * block_size, device="cuda", dtype=torch.int64)[
        :num_ctx
    ]
    slots[0] = -1

    rope = get_rope(
        hd,
        max_position=8192,
        is_neox_style=True,
        rope_parameters={"rope_theta": 1000000.0},
        dtype=torch.bfloat16,
    ).to(device="cuda")

    is_fp8 = kv_cache_dtype != "auto"
    cache_storage_dtype = torch.uint8 if is_fp8 else torch.bfloat16
    fused_caches = [
        torch.zeros(
            num_blocks,
            nkv,
            block_size,
            2 * hd,
            device="cuda",
            dtype=cache_storage_dtype,
        )
        for _ in range(num_layers)
    ]
    ref_caches = [c.clone() for c in fused_caches]

    fake_attns = []
    fake_layers = []
    for i in range(num_layers):
        attn = SimpleNamespace(
            kv_cache=fused_caches[i],
            kv_cache_dtype=kv_cache_dtype,
            kv_sharing_target_layer_name=None,
            attn_backend=SimpleNamespace(get_name=lambda: "FLASH_ATTN"),
            impl=SimpleNamespace(dcp_world_size=1),
            _k_scale=torch.tensor(1.0, device="cuda", dtype=torch.float32),
            _v_scale=torch.tensor(1.0, device="cuda", dtype=torch.float32),
        )
        fake_attns.append(attn)
        fake_layers.append(
            SimpleNamespace(
                self_attn=SimpleNamespace(
                    v_scale=None,
                    head_dim=hd,
                    rotary_emb=rope,
                    attn=attn,
                )
            )
        )

    model = DFlashQwen3Model.__new__(DFlashQwen3Model)
    model.layers = fake_layers
    model._attn_layers = fake_attns
    model._k_norm_weights = k_norm_weights
    model._rms_norm_eps = eps
    model._rope_is_neox = True
    model._context_cache_ptrs = None
    model._context_scale_ptrs = None
    model._context_cache_addresses = None

    assert model._try_store_fused_context_kv(kv, positions, slots) is True
    ptrs_before = model._context_cache_ptrs.data_ptr()
    assert model._try_store_fused_context_kv(kv, positions, slots) is True
    assert model._context_cache_ptrs.data_ptr() == ptrs_before

    # Reference unfused path.
    all_kv = kv.permute(2, 1, 0, 3, 4).contiguous()
    all_k, all_v = all_kv[0], all_kv[1]
    all_k_normed = torch.empty_like(all_k)
    ops.rms_norm(all_k_normed, all_k, k_norm_weights, eps)
    all_k_flat = all_k_normed.view(num_layers * num_ctx, -1)
    ops.rotary_embedding(
        positions.repeat(num_layers),
        all_k_flat,
        None,
        hd,
        rope.cos_sin_cache,
        True,
    )
    all_k_final = all_k_normed.view(num_layers, num_ctx, nkv, hd)
    for i in range(num_layers):
        k_cache, v_cache = ref_caches[i].transpose(1, 2).split(hd, dim=-1)
        ops.reshape_and_cache_flash(
            all_k_final[i],
            all_v[i],
            k_cache,
            v_cache,
            slots,
            kv_cache_dtype,
            fake_attns[i]._k_scale,
            fake_attns[i]._v_scale,
        )

    for i in range(num_layers):
        if is_fp8:
            got_f = fused_caches[i].view(torch.float8_e4m3fn).float()
            ref_f = ref_caches[i].view(torch.float8_e4m3fn).float()
            torch.testing.assert_close(got_f, ref_f, rtol=0.125, atol=0.0625)
        else:
            torch.testing.assert_close(
                fused_caches[i], ref_caches[i], rtol=0.015625, atol=0.015625
            )

    # Verify zero-allocation CUDA graph capture/replay after pointer warmup.
    for c in fused_caches:
        c.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ok = model._try_store_fused_context_kv(kv, positions, slots)
    assert ok is True
    for c in fused_caches:
        c.zero_()
    g.replay()
    torch.cuda.synchronize()
    for i in range(num_layers):
        if is_fp8:
            got_f = fused_caches[i].view(torch.float8_e4m3fn).float()
            ref_f = ref_caches[i].view(torch.float8_e4m3fn).float()
            torch.testing.assert_close(got_f, ref_f, rtol=0.125, atol=0.0625)
        else:
            torch.testing.assert_close(
                fused_caches[i], ref_caches[i], rtol=0.015625, atol=0.015625
            )
