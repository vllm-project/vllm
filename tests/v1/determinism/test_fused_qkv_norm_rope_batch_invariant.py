# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused QKV norm + RoPE kernel must keep the bits of the unfused BI layers."""

from unittest import mock

import pytest
import torch
from transformers import AutoConfig
from utils import skip_unsupported

from tests.config_utils import create_test_vllm_config
from vllm import envs
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    KernelConfig,
    set_current_vllm_config,
)
from vllm.config.kernel import IrOpPriorityConfig
from vllm.kernels.triton.fused_qkv_norm_rope import fused_qkv_norm_rope
from vllm.model_executor.models import gemma4
from vllm.platforms import current_platform

DEVICE = current_platform.device_type
EPS = 1e-6
MAX_POS = 4096


def _inputs(num_tokens: int, num_heads: int, num_kv_heads: int, head_dim: int):
    gen = torch.Generator().manual_seed(num_tokens + num_heads + head_dim)
    width = (num_heads + 2 * num_kv_heads) * head_dim
    # Extra leading row and trailing columns make qkv an offset, strided view.
    qkv = torch.randn(num_tokens + 1, width + head_dim, generator=gen)
    qkv = qkv.to(DEVICE, torch.bfloat16)[1:, :width]
    weights = (torch.randn(2, head_dim, generator=gen) + 1).to(DEVICE, torch.bfloat16)
    positions = torch.randint(0, MAX_POS, (num_tokens,), generator=gen).to(DEVICE)
    freqs = torch.outer(
        torch.arange(MAX_POS).float(),
        1e4 ** (-torch.arange(0, head_dim, 2).float() / head_dim),
    )
    cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(DEVICE, torch.bfloat16)
    return qkv, weights[0], weights[1], positions, cache


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int16)


@skip_unsupported
@pytest.mark.parametrize("head_dim", [256, 512])
def test_fused_qkv_norm_rope_batch_invariant(head_dim: int):
    num_tokens, num_heads, num_kv_heads = 32, 16, 8
    qkv, q_weight, k_weight, positions, cache = _inputs(
        num_tokens, num_heads, num_kv_heads, head_dim
    )
    shape = (num_heads, num_kv_heads, head_dim)
    batched = fused_qkv_norm_rope(
        qkv, q_weight, k_weight, positions, cache, *shape, EPS
    )
    for i in range(num_tokens):
        row = slice(i, i + 1)
        solo = fused_qkv_norm_rope(
            qkv[row], q_weight, k_weight, positions[row], cache, *shape, EPS
        )
        for out, ref in zip(solo, batched):
            assert torch.equal(_bits(out[0]), _bits(ref[i]))


HALF_ROPE = {"rope_parameters": {"sliding_attention": {"partial_rotary_factor": 0.5}}}
VALID = {
    "ops": ["all"],
    "provider": "vllm_c",
    "dtype": "bfloat16",
    "bi": True,
    "mode": CompilationMode.NONE,
    "hf_kwargs": {},
    "layer_idx": 0,
}


@skip_unsupported
@pytest.mark.parametrize(
    ("change", "fused"),
    [
        ({}, True),
        ({"layer_idx": 1, "hf_kwargs": {"num_global_key_value_heads": 1}}, True),
        ({"provider": "native"}, False),
        ({"ops": ["all", "-rms_norm"]}, False),
        ({"ops": ["all", "-rotary_embedding"]}, False),
        ({"dtype": "float32"}, False),
        ({"bi": False}, False),
        ({"mode": CompilationMode.VLLM_COMPILE}, False),
        ({"hf_kwargs": {"head_dim": 128}}, False),
        ({"hf_kwargs": HALF_ROPE}, False),
    ],
)
def test_attention_fuses_only_where_bitwise_equal(
    dist_init, monkeypatch, change, fused
):
    case = VALID | change
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", case["bi"])
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    hf_config = AutoConfig.for_model(
        "gemma4_unified_text", hidden_size=64, num_hidden_layers=2, **case["hf_kwargs"]
    )
    priority = IrOpPriorityConfig(rotary_embedding=[case["provider"], "native"])
    config = create_test_vllm_config(
        model_config_kwargs={"dtype": case["dtype"]},
        compilation_config=CompilationConfig(mode=case["mode"], custom_ops=case["ops"]),
        kernel_config=KernelConfig(ir_op_priority=priority),
    )
    assert config.compilation_config.mode == case["mode"]
    per_layer = hf_config.per_layer_config[case["layer_idx"]]
    heads = (4, per_layer.num_key_value_heads, per_layer.head_dim)
    prefix = f"model.layers.{case['layer_idx']}.self_attn"
    with set_current_vllm_config(config), priority.set_priority():
        layer = gemma4.Gemma4Attention(
            hf_config, 64, *heads, MAX_POS, config.cache_config, prefix=prefix
        ).to(DEVICE, torch.bfloat16)
        fused &= current_platform.is_device_capability(90)
        assert layer.fuse_qkv_norm_rope is fused
        if not fused:
            return
        gen = torch.Generator().manual_seed(heads[1])
        for param in layer.parameters():
            param.data.copy_(torch.randn(param.shape, generator=gen))
        # The attention op needs the engine's KV cache, so only record its inputs.
        seen: list[tuple[torch.Tensor, ...]] = []
        layer.attn.forward = lambda *qkv: seen.append(qkv) or qkv[0]
        kernel = mock.Mock(wraps=gemma4.fused_qkv_norm_rope)
        monkeypatch.setattr(gemma4, "fused_qkv_norm_rope", kernel)
        for num_tokens in (1, 300, 2048):
            hidden = torch.randn(num_tokens, 64, generator=gen)
            positions = torch.randint(0, MAX_POS, (num_tokens,), generator=gen)
            for layer.fuse_qkv_norm_rope in (True, False):
                layer(positions.to(DEVICE), hidden.to(DEVICE, torch.bfloat16))
            for out, ref in zip(*seen[-2:]):
                assert torch.equal(_bits(out), _bits(ref))
        assert kernel.call_count == 3
