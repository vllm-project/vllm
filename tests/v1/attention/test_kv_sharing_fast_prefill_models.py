# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for KV-sharing fast prefill config guards and model post-ops."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.config import CacheConfig, DeviceConfig, ModelConfig, VllmConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.models.gemma3n import Gemma3nTextModel
from vllm.model_executor.models.gemma4 import Gemma4Model
from vllm.v1.attention.backends.utils import KVSharingFastPrefillMetadata

pytestmark = pytest.mark.cpu_test


@dataclass
class _FastPrefillMeta:
    logits_indices_padded: torch.Tensor
    num_logits_indices: int


assert isinstance(
    _FastPrefillMeta(torch.zeros(1, dtype=torch.int64), 1),
    KVSharingFastPrefillMetadata,
)


class _SimpleRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.5, 1.5, hidden_size))
        self.eps = eps
        self.seen_rows: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_rows.append(x.shape[0])
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms).to(x.dtype) * self.weight


def _write_tiny_config(tmp_path: Path) -> str:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "vocab_size": 128,
                "max_position_embeddings": 128,
            }
        )
    )
    return str(tmp_path)


def test_kv_sharing_fast_prefill_rejects_pooling_runner(tmp_path: Path):
    model_dir = _write_tiny_config(tmp_path)
    pooling_cfg = ModelConfig(
        model_dir,
        runner="pooling",
        dtype="float32",
        enforce_eager=True,
        skip_tokenizer_init=True,
    )
    with pytest.raises(ValueError, match="not compatible with pooling"):
        VllmConfig(
            model_config=pooling_cfg,
            cache_config=CacheConfig(kv_sharing_fast_prefill=True),
            device_config=DeviceConfig("cpu"),
        )

    gen_cfg = ModelConfig(
        model_dir,
        runner="generate",
        dtype="float32",
        enforce_eager=True,
        skip_tokenizer_init=True,
    )
    vllm_cfg = VllmConfig(
        model_config=gen_cfg,
        cache_config=CacheConfig(kv_sharing_fast_prefill=True),
        device_config=DeviceConfig("cpu"),
    )
    assert vllm_cfg.cache_config.kv_sharing_fast_prefill is True


def _make_gemma4_fast_prefill_model(
    hidden_size: int = 16,
    max_num_tokens: int = 32,
    layer_name: str = "model.layers.3.self_attn.attn",
):
    model = Gemma4Model.__new__(Gemma4Model)
    nn.Module.__init__(model)
    model.fast_prefill_enabled = True
    model.positions = torch.zeros(max_num_tokens, dtype=torch.int64)
    model.hidden_states = torch.zeros(
        (max_num_tokens, hidden_size), dtype=torch.float32
    )
    model.per_layer_inputs = None
    model.norm = _SimpleRMSNorm(hidden_size)
    model.layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(attn=SimpleNamespace(layer_name=layer_name))
        )
    ]

    self_weight = torch.randn(hidden_size, hidden_size) * 0.1
    cross_weight = torch.randn(hidden_size, hidden_size) * 0.1

    def self_decoder(
        input_ids=None,
        positions=None,
        inputs_embeds=None,
        per_layer_inputs=None,
        **kwargs,
    ):
        assert inputs_embeds is not None
        return inputs_embeds @ self_weight, per_layer_inputs, None

    def cross_decoder(positions, hidden_states, per_layer_inputs, **kwargs):
        return hidden_states + hidden_states @ cross_weight

    model.self_decoder = self_decoder
    model.cross_decoder = cross_decoder
    return model, layer_name


def test_gemma4_fast_prefill_norms_selected_rows_only():
    torch.manual_seed(0)
    batch_size, hidden_size = 16, 16
    model, layer_name = _make_gemma4_fast_prefill_model(hidden_size=hidden_size)

    positions = torch.arange(batch_size, dtype=torch.int64)
    inputs_embeds = torch.randn(batch_size, hidden_size)
    logits_indices = torch.tensor([3, 9, 15], dtype=torch.int64)
    # Include CUDA graph padding rows beyond num_logits_indices.
    logits_indices_padded = torch.tensor([3, 9, 15, 15, 15], dtype=torch.int64)
    meta = _FastPrefillMeta(
        logits_indices_padded=logits_indices_padded,
        num_logits_indices=3,
    )

    cfg = VllmConfig(device_config=DeviceConfig("cpu"))
    with set_forward_context({layer_name: meta}, vllm_config=cfg):
        out = model.forward(
            input_ids=None,
            positions=positions,
            intermediate_tensors=None,
            inputs_embeds=inputs_embeds,
        )

    assert model.norm.seen_rows == [3]
    assert out.shape == (batch_size, hidden_size)
    assert torch.isfinite(out).all()

    # Compare against full-sequence reference.
    model.norm.seen_rows.clear()
    with set_forward_context(None, vllm_config=cfg):
        full_out = model.forward(
            input_ids=None,
            positions=positions,
            intermediate_tensors=None,
            inputs_embeds=inputs_embeds,
        )

    assert model.norm.seen_rows == [batch_size]
    torch.testing.assert_close(
        out[logits_indices], full_out[logits_indices], atol=0, rtol=0
    )
    non_selected = torch.ones(batch_size, dtype=torch.bool)
    non_selected[logits_indices] = False
    assert (out[non_selected] == 0).all()


def _make_gemma3n_fast_prefill_model(
    hidden_size: int = 16,
    altup_num_inputs: int = 4,
    max_num_tokens: int = 32,
    layer_name: str = "model.layers.3.self_attn.attn",
):
    model = Gemma3nTextModel.__new__(Gemma3nTextModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        hidden_size=hidden_size,
        altup_num_inputs=altup_num_inputs,
    )
    model.fast_prefill_enabled = True
    model.positions = torch.zeros(max_num_tokens, dtype=torch.int64)
    model.hidden_states = torch.zeros(
        (max_num_tokens, hidden_size, altup_num_inputs), dtype=torch.float32
    )
    model.per_layer_inputs = torch.zeros((max_num_tokens, 2, 4), dtype=torch.float32)
    model.altup_unembed_projections = nn.ModuleList(
        [
            nn.Linear(hidden_size, hidden_size, bias=False)
            for _ in range(altup_num_inputs - 1)
        ]
    )
    model.norm = _SimpleRMSNorm(hidden_size)
    model.layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(attn=SimpleNamespace(layer_name=layer_name))
        )
    ]

    self_weight = torch.randn(hidden_size, hidden_size) * 0.1
    cross_weight = torch.randn(hidden_size, hidden_size) * 0.1
    last_cross_out: list[torch.Tensor] = []

    def self_decoder(
        input_ids=None,
        positions=None,
        inputs_embeds=None,
        per_layer_inputs=None,
        **kwargs,
    ):
        assert inputs_embeds is not None
        h = torch.einsum("bhi,hk->bki", inputs_embeds, self_weight)
        return h, per_layer_inputs

    def cross_decoder(positions, hidden_states, per_layer_inputs, **kwargs):
        out = hidden_states + torch.einsum("bhi,hk->bki", hidden_states, cross_weight)
        last_cross_out.append(out.clone())
        last_cross_out.append(out)
        return out

    model.self_decoder = self_decoder
    model.cross_decoder = cross_decoder
    return model, layer_name, last_cross_out


def test_gemma3n_fast_prefill_unembeds_and_norms_selected_rows_only():
    torch.manual_seed(1)
    batch_size, hidden_size, altup_num_inputs = 16, 16, 4
    model, layer_name, last_cross_out = _make_gemma3n_fast_prefill_model(
        hidden_size=hidden_size,
        altup_num_inputs=altup_num_inputs,
    )

    unembed_rows: list[int] = []
    orig_unembed = model.altup_unembed

    def spy_unembed(hidden_states: torch.Tensor) -> torch.Tensor:
        unembed_rows.append(hidden_states.shape[0])
        return orig_unembed(hidden_states)

    model.altup_unembed = spy_unembed  # type: ignore[method-assign]

    positions = torch.arange(batch_size, dtype=torch.int64)
    inputs_embeds = torch.randn(batch_size, hidden_size, altup_num_inputs)
    per_layer_inputs = torch.randn(batch_size, 2, 4)
    logits_indices = torch.tensor([2, 7, 15], dtype=torch.int64)
    logits_indices_padded = torch.tensor([2, 7, 15, 15, 15], dtype=torch.int64)
    meta = _FastPrefillMeta(
        logits_indices_padded=logits_indices_padded,
        num_logits_indices=3,
    )

    cfg = VllmConfig(device_config=DeviceConfig("cpu"))
    with set_forward_context({layer_name: meta}, vllm_config=cfg):
        out = model.forward(
            input_ids=None,
            positions=positions,
            per_layer_inputs=per_layer_inputs,
            inputs_embeds=inputs_embeds,
        )

    assert unembed_rows == [3]
    assert model.norm.seen_rows == [3]
    assert out.shape == (batch_size, hidden_size)
    assert torch.isfinite(out).all()
    # Selected-row clone prevents in-place mutation of cross_decoder output.
    torch.testing.assert_close(last_cross_out[0], last_cross_out[1], atol=0, rtol=0)

    # Compare against full-sequence reference.
    unembed_rows.clear()
    model.norm.seen_rows.clear()
    with set_forward_context(None, vllm_config=cfg):
        full_out = model.forward(
            input_ids=None,
            positions=positions,
            per_layer_inputs=per_layer_inputs,
            inputs_embeds=inputs_embeds,
        )

    assert unembed_rows == [batch_size]
    assert model.norm.seen_rows == [batch_size]
    torch.testing.assert_close(
        out[logits_indices], full_out[logits_indices], atol=1e-5, rtol=1e-5
    )
    non_selected = torch.ones(batch_size, dtype=torch.bool)
    non_selected[logits_indices] = False
    assert (out[non_selected] == 0).all()
