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


@pytest.mark.parametrize("native_output_dtype", [None, torch.float8_e4m3fn])
def test_preallocated_attn_output_coalesces_fused_qkv_split_graph(
    native_output_dtype: torch.dtype | None,
):
    """Pre-allocating 3D attention output before gemma4_qkv_norm_rope_kv_scatter
    leaves zero non-splitting FX nodes between the fused QKV op and
    unified_attention_with_output, so piecewise split_graph coalesces them
    into one splitting submodule with no empty CUDA-graph subgraph between."""
    if not hasattr(torch.ops.vllm, "gemma4_qkv_norm_rope_kv_scatter"):
        pytest.skip(
            "gemma4_qkv_norm_rope_kv_scatter custom op is only registered on CUDA"
        )

    from torch.fx.experimental.proxy_tensor import make_fx

    from vllm.compilation.backends import split_graph
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.utils.torch_utils import _encode_layer_name

    num_q_heads = 16
    num_kv_heads = 8
    head_dim = 256
    qkv_dim = (num_q_heads + 2 * num_kv_heads) * head_dim

    attn = object.__new__(Attention)
    attn.num_heads = num_q_heads
    attn.num_kv_heads = num_kv_heads
    attn.head_size = head_dim
    attn.head_size_v = head_dim
    attn.query_quant = None
    attn.use_direct_call = False
    attn.layer_name = "layer0"
    attn.kv_sharing_target_layer_name = None
    attn.attn_backend = SimpleNamespace(forward_includes_kv_cache_update=False)
    attn.impl = SimpleNamespace(native_output_dtype=native_output_dtype)

    cos_sin = torch.empty((64, head_dim), dtype=torch.float32)
    q_norm_w = torch.ones(head_dim, dtype=torch.bfloat16)
    k_norm_w = torch.ones(head_dim, dtype=torch.bfloat16)
    encoded_name = _encode_layer_name("layer0")

    def run_layer(
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        qkv: torch.Tensor,
        cos_sin_t: torch.Tensor,
        q_norm_t: torch.Tensor,
        k_norm_t: torch.Tensor,
        *,
        prealloc: bool,
    ) -> torch.Tensor:
        qkv_act = qkv + 1.0
        pre_out = (
            attn.alloc_output(
                hidden_states.shape[0],
                hidden_states.dtype,
                hidden_states.device,
            )
            if prealloc
            else None
        )
        q_out = torch.empty(
            (qkv_act.shape[0], num_q_heads, head_dim),
            dtype=torch.bfloat16,
            device=qkv_act.device,
        )
        kv_dep = torch.ops.vllm.gemma4_qkv_norm_rope_kv_scatter(
            q_out,
            qkv_act,
            positions,
            cos_sin_t,
            q_norm_t,
            k_norm_t,
            encoded_name,
            num_q_heads,
            num_kv_heads,
            head_dim,
            128,
            False,
            False,
            1e-6,
            False,
            True,
        )
        out = attn.forward(
            q_out,
            None,
            None,
            output_dtype=hidden_states.dtype,
            kv_cache_dummy_dep=kv_dep,
            output=pre_out,
        )
        return out + 2.0

    pos_in = torch.arange(4, dtype=torch.int64)
    hidden = torch.empty((4, num_q_heads * head_dim), dtype=torch.bfloat16)
    qkv_in = torch.empty((4, qkv_dim), dtype=torch.bfloat16)
    split_ops = [
        "vllm::gemma4_qkv_norm_rope_kv_scatter",
        "vllm::unified_attention_with_output",
    ]

    # Without pre-allocation, empty() + view() sit between the two splitting
    # ops, creating an extra empty non-splitting subgraph and preventing
    # consecutive splitting-op coalescing (5 submodules instead of 3).
    gm_uncoalesced = make_fx(
        lambda p, h, q, cs, qn, kn: run_layer(p, h, q, cs, qn, kn, prealloc=False),
        tracing_mode="symbolic",
    )(pos_in, hidden, qkv_in, cos_sin, q_norm_w, k_norm_w)
    _, uncoalesced_items = split_graph(gm_uncoalesced, split_ops)
    assert len(uncoalesced_items) == 5
    assert [it.is_splitting_graph for it in uncoalesced_items] == [
        False,
        True,
        False,
        True,
        False,
    ]

    # With pre-allocation, both splitting ops coalesce into a single splitting
    # submodule and no intermediate empty subgraph is emitted.
    gm_coalesced = make_fx(
        lambda p, h, q, cs, qn, kn: run_layer(p, h, q, cs, qn, kn, prealloc=True),
        tracing_mode="symbolic",
    )(pos_in, hidden, qkv_in, cos_sin, q_norm_w, k_norm_w)
    _, coalesced_items = split_graph(gm_coalesced, split_ops)
    assert len(coalesced_items) == 3
    assert [it.is_splitting_graph for it in coalesced_items] == [False, True, False]
    splitting_targets = [
        str(n.target)
        for n in coalesced_items[1].graph.graph.nodes
        if n.op == "call_function"
    ]
    assert "vllm.gemma4_qkv_norm_rope_kv_scatter.default" in splitting_targets
    assert "vllm.unified_attention_with_output.default" in splitting_targets

    # Passing a wrong-dtype pre-allocated buffer fails loudly.
    bad_out = torch.empty((4, num_q_heads, head_dim), dtype=torch.float32)
    with pytest.raises(AssertionError, match="Pre-allocated attention output"):
        attn.forward(
            torch.empty((4, num_q_heads, head_dim), dtype=torch.bfloat16),
            None,
            None,
            output_dtype=torch.bfloat16,
            output=bad_out,
        )
