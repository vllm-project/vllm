# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for IQuestLoopCoder loop gate projection and weight loading."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config import (
    CacheConfig,
    CompilationConfig,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.model_executor.layers.linear import LinearMethodBase
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.models import iquest_loopcoder


def _reference_gate(
    query_by_token: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Original O(H^2) diagonal-extraction implementation."""
    num_tokens, num_heads, head_dim = query_by_token.shape
    query_flat = query_by_token.transpose(0, 1).reshape(-1, head_dim)
    gate_logits_flat = torch.nn.functional.linear(query_flat, weight, bias)
    gate_logits = gate_logits_flat.reshape(num_heads, num_tokens, num_heads)
    gate_logits = torch.diagonal(gate_logits, dim1=0, dim2=2)
    return torch.sigmoid(gate_logits).unsqueeze(-1)


class _DummyAttention(nn.Module):
    """Minimal attention stub for exercising LoopCoderAttention loop mixing."""

    def __init__(self, num_heads, head_size, scale, num_kv_heads, **kwargs):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.prefix = kwargs["prefix"]
        self.last_k = None
        self.last_v = None
        self.cached_v = None

    def forward(self, q, k, v):
        self.last_k = k
        self.last_v = v
        if v is not None:
            self.cached_v = v
            return q * 0.5 + 0.25
        # Read-only pass from Loop 0 cache.
        assert self.cached_v is not None
        return q * -0.25 + 0.75


class _MockQuantLinearMethod(LinearMethodBase):
    """Non-unquantized LinearMethodBase to verify quantized fallback path."""

    def __init__(self) -> None:
        self.apply_calls = 0

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight = nn.Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.apply_calls += 1
        return torch.nn.functional.linear(x, layer.weight, bias)


class _MockQuantConfig:
    online_quantization_config = None

    def get_quant_method(self, layer, prefix):
        return _MockQuantLinearMethod()


def _make_vllm_config(num_heads: int = 8, head_dim: int = 16, num_layers: int = 2):
    hf_config = SimpleNamespace(
        vocab_size=64,
        hidden_size=num_heads * head_dim,
        intermediate_size=num_heads * head_dim * 2,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads // 2,
        num_hidden_layers=num_layers,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        loop_num=2,
        loop_window_size=16,
        tie_word_embeddings=False,
        is_causal=True,
    )
    vc = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        cache_config=CacheConfig(),
        compilation_config=CompilationConfig(mode=0, custom_ops=["none"]),
    )
    vc.model_config = SimpleNamespace(
        hf_config=hf_config, head_dtype=None, dtype=torch.float32
    )
    vc.quant_config = None
    return vc


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1)])
@torch.inference_mode()
def test_loop_gate_projection_matches_reference(monkeypatch, dtype, tp_size, tp_rank):
    monkeypatch.setattr(
        parallel_state,
        "_TP",
        SimpleNamespace(world_size=tp_size, rank_in_group=tp_rank),
    )
    vc = _make_vllm_config(num_heads=8, head_dim=16)
    with set_current_vllm_config(vc):
        gate_module = iquest_loopcoder.LoopGateProjection(
            total_num_heads=8, head_dim=16
        ).to(dtype)

    torch.manual_seed(0)
    full_weight = torch.randn(8, 16, dtype=dtype)
    full_bias = torch.randn(8, dtype=dtype)
    gate_module.gate_proj.weight.weight_loader(
        gate_module.gate_proj.weight, full_weight
    )
    gate_module.gate_proj.bias.weight_loader(gate_module.gate_proj.bias, full_bias)
    if isinstance(gate_module.gate_proj.quant_method, QuantizeMethodBase):
        gate_module.gate_proj.quant_method.process_weights_after_loading(
            gate_module.gate_proj
        )

    local_heads = 8 // tp_size
    start = tp_rank * local_heads
    end = start + local_heads
    q_by_token = torch.randn(13, local_heads, 16, dtype=dtype)

    expected = _reference_gate(q_by_token, full_weight[start:end], full_bias[start:end])
    actual = gate_module.compute_per_head_gate(q_by_token)
    assert actual.shape == (13, local_heads, 1)
    assert actual.dtype == dtype
    atol = 1e-5 if dtype == torch.float32 else 1e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    # Legacy forward([H, T, D]) -> [T, H * D] remains identical.
    actual_flat = gate_module(q_by_token.transpose(0, 1))
    expected_flat = expected.expand(-1, -1, 16).reshape(13, local_heads * 16)
    torch.testing.assert_close(actual_flat, expected_flat, atol=atol, rtol=rtol)


@torch.inference_mode()
def test_loop_gate_projection_quantized_fallback(monkeypatch):
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)
    )
    vc = _make_vllm_config(num_heads=4, head_dim=8)
    with set_current_vllm_config(vc):
        gate_module = iquest_loopcoder.LoopGateProjection(
            total_num_heads=4, head_dim=8, quant_config=_MockQuantConfig()
        )
    torch.manual_seed(1)
    gate_module.gate_proj.weight.copy_(torch.randn(4, 8))
    gate_module.gate_proj.bias.copy_(torch.randn(4))
    q_by_token = torch.randn(7, 4, 8)
    expected = _reference_gate(
        q_by_token, gate_module.gate_proj.weight, gate_module.gate_proj.bias
    )
    actual = gate_module.compute_per_head_gate(q_by_token)
    assert gate_module.gate_proj.quant_method.apply_calls == 1
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@torch.inference_mode()
def test_loop_coder_attention_blend_matches_reference(monkeypatch):
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(iquest_loopcoder, "Attention", _DummyAttention)
    vc = _make_vllm_config(num_heads=4, head_dim=8, num_layers=1)
    cfg = vc.model_config.hf_config
    with set_current_vllm_config(vc):
        attn = iquest_loopcoder.LoopCoderAttention(
            config=cfg,
            hidden_size=cfg.hidden_size,
            num_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            cache_config=vc.cache_config,
            prefix="model.layers.0.self_attn",
            layer_idx=0,
        )
        gate_proj = iquest_loopcoder.LoopGateProjection(
            total_num_heads=cfg.num_attention_heads, head_dim=8
        )
    torch.manual_seed(2)
    for p in list(attn.parameters()) + list(gate_proj.parameters()):
        p.normal_(std=0.05)

    positions = torch.arange(5)
    hidden = torch.randn(5, cfg.hidden_size)
    # Run loop 0 to populate cache, then loop 1 to exercise blended attention.
    _ = attn(positions, hidden, loop_idx=0)
    actual = attn(positions, hidden, loop_idx=1, gate_proj=gate_proj)

    qkv, _ = attn.qkv_proj(hidden)
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    q, k = attn.rotary_emb(positions, q, k)
    global_out = attn.attn[0](q, None, None)
    local_out = attn.attn[1](q, k, v)
    gate_flat = gate_proj(q.view(5, 4, 8).transpose(0, 1))
    expected_mix = global_out * gate_flat + local_out * (1 - gate_flat)
    expected, _ = attn.o_proj(expected_mix)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("use_canonical_prefix", [False, True])
@torch.inference_mode()
def test_load_weights_handles_hf_and_canonical_gate_names(
    monkeypatch, use_canonical_prefix
):
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(iquest_loopcoder, "Attention", _DummyAttention)
    monkeypatch.setattr(
        iquest_loopcoder,
        "make_layers",
        lambda n, fn, prefix="": (
            0,
            n,
            nn.ModuleList([fn(f"{prefix}.{i}") for i in range(n)]),
        ),
    )
    vc = _make_vllm_config(num_heads=4, head_dim=8, num_layers=2)
    with set_current_vllm_config(vc):
        model = iquest_loopcoder.IQuestLoopCoderModel(vllm_config=vc, prefix="model")

    torch.manual_seed(3)
    w0 = torch.randn(4, 8)
    b0 = torch.randn(4)
    if use_canonical_prefix:
        weights = [
            ("gate_projections.0.gate_proj.weight", w0),
            ("gate_projections.0.gate_proj.bias", b0),
        ]
    else:
        weights = [
            ("gate_projections.0.weight", w0),
            ("gate_projections.0.bias", b0),
        ]
    loaded = model.load_weights(weights)
    assert loaded == {
        "gate_projections.0.gate_proj.weight",
        "gate_projections.0.gate_proj.bias",
    }
    torch.testing.assert_close(model.gate_projections[0].gate_proj.weight, w0)
    torch.testing.assert_close(model.gate_projections[0].gate_proj.bias, b0)
