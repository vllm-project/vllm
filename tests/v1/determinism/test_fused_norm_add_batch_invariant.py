# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused norm + add kernels must keep the bits of the unfused BI layers."""

import os

import pytest
import torch
from transformers import AutoConfig

from tests.config_utils import create_test_vllm_config
from vllm import envs
from vllm.config import CompilationConfig, CompilationMode, set_current_vllm_config
from vllm.kernels.triton.fused_norm_add import fused_norm_add_norm, fused_norm_add_scale
from vllm.model_executor.models import gemma4
from vllm.platforms import current_platform

# The C++ fused_add_rms_norm reads this once per process to pick its launch.
pytestmark = pytest.mark.skipif(
    os.getenv("VLLM_BATCH_INVARIANT") != "1"
    or not (current_platform.is_cuda() and current_platform.is_device_capability(90)),
    reason="needs VLLM_BATCH_INVARIANT=1 on Hopper",
)

DEVICE = current_platform.device_type
EPS = 1e-6
TINY = {"hidden_size": 3840, "intermediate_size": 64, "num_hidden_layers": 1}
MOE = {"num_experts": 4, "top_k_experts": 2, "moe_intermediate_size": 64}
VALID = {"ops": ["all"], "dtype": "bfloat16", "bi": True, "mode": CompilationMode.NONE}


def _inputs(num_tokens: int, hidden: int, kind: str = "wide"):
    gen = torch.Generator().manual_seed(num_tokens + hidden)
    x, residual = torch.randn(2, num_tokens, hidden, generator=gen)
    weights = torch.randn(3, hidden, generator=gen) * 0.5 + 1
    if kind == "wide":
        x *= torch.exp2(torch.randint(-12, 12, (num_tokens, 1), generator=gen).float())
    elif kind == "cancel":
        norm = x / x.square().mean(-1, keepdim=True).sqrt() * weights[0]
        residual = residual * 1e-2 - norm
    tensors = (x, residual, *weights, torch.tensor([0.7]))
    return [t.to(DEVICE, torch.bfloat16) for t in tensors]


@pytest.mark.parametrize(
    ("change", "fused"),
    [
        ({}, True),
        ({"hf": {"hidden_size": 5376}}, True),
        ({"ops": ["all", "-rms_norm"]}, False),
        ({"dtype": "float32"}, False),
        ({"bi": False}, False),
        ({"mode": CompilationMode.VLLM_COMPILE}, False),
        ({"hf": {"hidden_size": 2560}}, False),
        ({"hf": MOE}, False),
        ({"hf": {"hidden_size_per_layer_input": 256}}, False),
    ],
)
@pytest.mark.parametrize("kind", ["randn", "wide", "cancel"])
def test_fused_layer_tail(dist_init, monkeypatch, change, fused, kind):
    case = VALID | change
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", case["bi"])
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    hf_config = AutoConfig.for_model("gemma4_unified_text", **TINY | case.get("hf", {}))
    config = create_test_vllm_config(
        model_config_kwargs={"dtype": case["dtype"]},
        compilation_config=CompilationConfig(mode=case["mode"], custom_ops=case["ops"]),
    )
    assert config.compilation_config.mode == case["mode"]
    with set_current_vllm_config(config):
        layer = gemma4.Gemma4DecoderLayer(hf_config, config.cache_config, prefix="l.0")
        layer.to(DEVICE, torch.bfloat16)
        assert layer.fuse_layer_tail is fused
        for n in (1, 7, 2048) if fused else ():
            x, residual, w1, w2, w3, scale = _inputs(n, layer.hidden_size, kind)
            torch.nn.init.normal_(layer.mlp.gate_up_proj.weight)
            torch.nn.init.normal_(layer.mlp.down_proj.weight)
            layer.post_attention_layernorm.weight.data.copy_(w1)
            layer.pre_feedforward_layernorm.weight.data.copy_(w2)
            layer.post_feedforward_layernorm.weight.data.copy_(w3)
            layer.layer_scalar.copy_(scale)
            # The attention op needs the engine's KV cache, so only its output is fixed.
            layer.self_attn.forward = lambda *_, x=x, **__: x
            wide = torch.cat([residual, residual[:, : n % 2]], dim=1)
            outs = []
            for layer.fuse_layer_tail in (True, False):
                out = layer(None, wide.clone()[:, : layer.hidden_size], None)[0]
                outs.append(out.view(torch.int16))
            assert torch.equal(*outs)


@pytest.mark.parametrize("hidden", [3840, 5376])
def test_fused_norm_add_batch_invariant(hidden: int):
    x, residual, w1, w2, _, scale = _inputs(64, hidden)
    batched = fused_norm_add_norm(x, residual.clone(), w1, w2, EPS)
    batched += (fused_norm_add_scale(x, residual, w1, scale, EPS),)
    for i in range(64):
        row = slice(i, i + 1)
        solo = fused_norm_add_norm(x[row], residual[row].clone(), w1, w2, EPS)
        solo += (fused_norm_add_scale(x[row], residual[row], w1, scale, EPS),)
        for out, ref in zip(solo, batched):
            assert torch.equal(out[0].view(torch.int16), ref[i].view(torch.int16))


def test_fused_norm_add_rejects_unvalidated_inputs():
    x, res, w1, w2, _, scale = _inputs(4, 3840)
    strided = torch.stack([w1, w2], 1)[:, 0]
    bad = [(x, res, w, scale) for w in (strided, w1[:1], w1.float())]
    for args in [*bad, (x.float(), res, w1, scale), (x, res, w1, scale.float())]:
        with pytest.raises(AssertionError):
            fused_norm_add_scale(*args, EPS)
    with pytest.raises(AssertionError):
        fused_norm_add_norm(x, res, w1, w2.float(), EPS)
