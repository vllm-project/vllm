# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for Gemma 4 SWA NVFP4 fused QKV-norm + RoPE + KV-scatter gating
and layout validation."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fusion import gemma4_qkv_fusion as qkv_mod


def test_is_gemma4_qkv_fusion_supported_nvfp4(monkeypatch):
    monkeypatch.setattr(qkv_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        qkv_mod.current_platform,
        "has_device_capability",
        lambda cap: cap <= 100,
    )
    monkeypatch.setattr(qkv_mod, "_load_qkv_cuda_launcher", lambda: object())
    monkeypatch.setattr(qkv_mod, "_load_qkv_nvfp4_launcher", lambda: object())

    assert qkv_mod.is_gemma4_qkv_fusion_supported(256, "nvfp4", True, nvfp4_trtllm=True)
    assert not qkv_mod.is_gemma4_qkv_fusion_supported(
        256, "nvfp4", True, nvfp4_trtllm=False
    )
    assert not qkv_mod.is_gemma4_qkv_fusion_supported(256, "nvfp4", True)
    assert not qkv_mod.is_gemma4_qkv_fusion_supported(
        512, "nvfp4", True, nvfp4_trtllm=True
    )
    assert not qkv_mod.is_gemma4_qkv_fusion_supported(
        256, "nvfp4_4over6", True, nvfp4_trtllm=True
    )
    assert not qkv_mod.is_gemma4_qkv_fusion_supported(
        256, "nvfp4", False, nvfp4_trtllm=True
    )

    monkeypatch.setattr(qkv_mod, "_load_qkv_nvfp4_launcher", lambda: None)
    assert not qkv_mod.is_gemma4_qkv_fusion_supported(
        256, "nvfp4", True, nvfp4_trtllm=True
    )


def test_nvfp4_qkv_fusion_validates_layout_and_dispatches(monkeypatch):
    num_tokens = 4
    num_q_heads = 32
    num_kv_heads = 16
    head_dim = 256
    block_size = 32
    full_dim = head_dim // 2 + head_dim // 16  # 144

    q_out = torch.empty((num_tokens, num_q_heads, head_dim), dtype=torch.bfloat16)
    qkv = torch.empty(
        (num_tokens, (num_q_heads + 2 * num_kv_heads) * head_dim),
        dtype=torch.bfloat16,
    )
    positions = torch.arange(num_tokens, dtype=torch.int64)
    cos_sin = torch.empty((64, head_dim), dtype=torch.float32)
    q_norm_w = torch.ones(head_dim, dtype=torch.bfloat16)
    k_norm_w = torch.ones(head_dim, dtype=torch.bfloat16)
    slots = torch.arange(num_tokens, dtype=torch.int64)
    layer = SimpleNamespace(
        _q_scale=torch.ones(1, dtype=torch.float32),
        _k_scale=torch.ones(1, dtype=torch.float32),
        _v_scale=torch.ones(1, dtype=torch.float32),
    )

    # Simulate a BLHNC slice: [num_blocks, num_layers=5, 2*H_kv, block_size, full_dim]
    blhnc_raw = torch.empty(
        (8, 5, 2 * num_kv_heads, block_size, full_dim), dtype=torch.uint8
    )
    kv_blhnc = blhnc_raw[:, 2]

    captured = []

    def fake_launcher(*args):
        captured.append(args)
        return 0

    monkeypatch.setattr(qkv_mod, "_load_qkv_nvfp4_launcher", lambda: fake_launcher)
    monkeypatch.setattr(qkv_mod, "_resolve_layer_name", lambda x: "layer0")
    monkeypatch.setattr(
        qkv_mod,
        "get_attention_context",
        lambda _name: (object(), layer, kv_blhnc, slots),
    )
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _dev: SimpleNamespace(cuda_stream=12345),
    )

    with pytest.raises(ValueError, match="mutually exclusive"):
        qkv_mod._gemma4_qkv_norm_rope_kv_scatter(
            q_out,
            qkv,
            positions,
            cos_sin,
            q_norm_w,
            k_norm_w,
            "layer0",
            num_q_heads,
            num_kv_heads,
            head_dim,
            128,
            False,
            False,
            1e-6,
            k_eq_v_single_store=True,
            kv_nvfp4=True,
        )

    out = qkv_mod._gemma4_qkv_norm_rope_kv_scatter(
        q_out,
        qkv,
        positions,
        cos_sin,
        q_norm_w,
        k_norm_w,
        "layer0",
        num_q_heads,
        num_kv_heads,
        head_dim,
        128,
        False,
        False,
        1e-6,
        k_eq_v_single_store=False,
        kv_nvfp4=True,
    )
    assert out.numel() == 0
    assert len(captured) == 1
    args = captured[0]
    assert args[24] == block_size
    assert args[25] == kv_blhnc.stride(0)
    assert args[26] == block_size * full_dim
    assert args[27] == full_dim

    # Bad block_size (not multiple of 4) fails loudly.
    bad_kv = torch.empty((2, 2 * num_kv_heads, 6, full_dim), dtype=torch.uint8)
    monkeypatch.setattr(
        qkv_mod,
        "get_attention_context",
        lambda _name: (object(), layer, bad_kv, slots),
    )
    with pytest.raises(ValueError, match="NVFP4 fused QKV"):
        qkv_mod._gemma4_qkv_norm_rope_kv_scatter(
            q_out,
            qkv,
            positions,
            cos_sin,
            q_norm_w,
            k_norm_w,
            "layer0",
            num_q_heads,
            num_kv_heads,
            head_dim,
            128,
            False,
            False,
            1e-6,
            k_eq_v_single_store=False,
            kv_nvfp4=True,
        )
