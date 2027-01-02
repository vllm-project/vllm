# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AMD Flint model initialization, fusion, and MoE correctness tests."""

import json

import pytest
import torch

import vllm.models.flint.amd.model as flint_amd_model
from vllm.config import (
    AttentionConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.load import LoadConfig
from vllm.config.quantization import QuantizationConfigArgs
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.online.mxfp8 import (
    Mxfp8OnlineLinearMethod,
    Mxfp8OnlineMoEMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Static
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.reload.meta import materialize_meta_tensor
from vllm.models.flint.amd.model import (
    FlintForCausalLM,
    FlintSparseMoeBlock,
    _flint_gguf_quant_config,
)
from vllm.models.flint.common.gguf_nvfp4 import dequantize_nvfp4
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm-only test")


def _materialize_meta_params(module: torch.nn.Module, device: torch.device) -> None:
    for mod in module.modules():
        for name, param in list(mod.named_parameters(recurse=False)):
            if param.is_meta:
                with torch.device(device):
                    setattr(mod, name, materialize_meta_tensor(param))


def _tiny_vllm_config(tmp_path, *, quant_config=None, **vllm_config_kwargs):
    config = {
        "architectures": ["FlintForCausalLM"],
        "model_type": "flint",
        "vocab_size": 128,
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "max_position_embeddings": 128,
        "layer_types": ["sliding_attention", "full_attention"],
        "no_rope_layer_indices": [1],
        "sliding_window": 64,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
        "num_experts_per_tok": 2,
        "num_experts": 4,
        "torch_dtype": "bfloat16",
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    model_config = ModelConfig(
        model=str(tmp_path),
        dtype="bfloat16",
        max_model_len=128,
        skip_tokenizer_init=True,
    )
    return VllmConfig(
        model_config=model_config,
        load_config=LoadConfig(load_format="dummy"),
        quant_config=quant_config,
        **vllm_config_kwargs,
    )


def test_flint_amd_attention_uses_fp32_rope_and_kv_bypass(tmp_path, dist_init):
    vllm_config = _tiny_vllm_config(tmp_path)
    model = get_model_loader(vllm_config.load_config).load_model(
        vllm_config, vllm_config.model_config
    )
    sliding_attn = model.model.layers[0].self_attn
    full_attn = model.model.layers[1].self_attn

    assert sliding_attn.rotary_emb is not None
    assert sliding_attn.rotary_emb.cos_sin_cache.dtype == torch.float32
    assert full_attn.rotary_emb is None

    for attn in (sliding_attn, full_attn):
        assert attn.fuse_kv_insert is True
        assert attn.attn.kv_cache_update_bypass is True


def test_flint_amd_fp8_e5m2_disables_kv_bypass(tmp_path, dist_init):
    from vllm.config import CacheConfig

    vllm_config = _tiny_vllm_config(
        tmp_path,
        cache_config=CacheConfig(cache_dtype="fp8_e5m2"),
    )
    model = get_model_loader(vllm_config.load_config).load_model(
        vllm_config, vllm_config.model_config
    )
    for layer in model.model.layers:
        assert not layer.self_attn.fuse_kv_insert
        assert not layer.self_attn.attn.kv_cache_update_bypass


def test_flint_amd_triton_attention_disables_kv_bypass(tmp_path, dist_init):
    vllm_config = _tiny_vllm_config(
        tmp_path,
        attention_config=AttentionConfig(backend=AttentionBackendEnum.TRITON_ATTN),
    )
    model = get_model_loader(vllm_config.load_config).load_model(
        vllm_config, vllm_config.model_config
    )
    for layer in model.model.layers:
        assert not layer.self_attn.fuse_kv_insert
        assert not layer.self_attn.attn.kv_cache_update_bypass


def test_flint_amd_tiny_model_initializes_with_dummy_weights(tmp_path, dist_init):
    vllm_config = _tiny_vllm_config(tmp_path)
    model_config = vllm_config.model_config
    model = get_model_loader(vllm_config.load_config).load_model(
        vllm_config, model_config
    )

    assert model.__class__.__module__ == "vllm.models.flint.amd.model"
    assert len(model.model.layers) == 2
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())


@torch.inference_mode()
def test_flint_amd_tiny_model_runs_moe_and_logits(tmp_path, dist_init, workspace_init):
    vllm_config = _tiny_vllm_config(tmp_path)
    model = get_model_loader(vllm_config.load_config).load_model(
        vllm_config, vllm_config.model_config
    )
    num_tokens = 32
    hidden_states = torch.randn(
        num_tokens,
        model.config.hidden_size,
        device=next(model.parameters()).device,
        dtype=model.config.torch_dtype,
    )

    with set_forward_context(None, vllm_config, num_tokens=hidden_states.shape[0]):
        hidden_states = model.model.layers[0].mlp(hidden_states)
    logits = model.compute_logits(hidden_states)

    assert hidden_states.shape == (num_tokens, model.config.hidden_size)
    assert logits is not None
    assert logits.shape == (num_tokens, model.config.vocab_size)
    assert torch.isfinite(hidden_states).all()
    assert torch.isfinite(logits).all()


def _moe_fp32_reference(
    x: torch.Tensor,
    router_w: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    shared_gate_up: torch.Tensor,
    shared_down: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Exact FP32 reference for Flint's sigmoid-routed MoE + shared expert."""
    x_f = x.float()
    logits = x_f @ router_w.float().T
    scores = torch.sigmoid(logits)
    top_w, top_ids = scores.topk(top_k, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)

    inter = w13.shape[1] // 2
    routed = torch.zeros_like(x_f)
    for e in range(w13.shape[0]):
        tok, slot = (top_ids == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        gu = x_f[tok] @ w13[e].float().T
        h = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
        y = h @ w2[e].float().T
        routed.index_add_(0, tok, top_w[tok, slot, None] * y)

    s_inter = shared_gate_up.shape[0] // 2
    s_gu = x_f @ shared_gate_up.float().T
    s_h = torch.nn.functional.silu(s_gu[:, :s_inter]) * s_gu[:, s_inter:]
    shared = s_h @ shared_down.float().T
    return routed + shared


def _random_nvfp4(shape: tuple[int, ...], gen: torch.Generator):
    *prefix, rows, cols = shape
    w = torch.randint(
        0,
        256,
        (*prefix, rows, cols // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    exp = torch.randint(2, 9, (*prefix, rows, cols // 16), device="cuda", generator=gen)
    man = torch.randint(0, 8, (*prefix, rows, cols // 16), device="cuda", generator=gen)
    s = ((exp << 3) | man).to(torch.uint8).view(torch.float8_e4m3fn)
    gs = torch.rand(prefix or (1,), device="cuda", generator=gen) * 2e-3 + 1e-3
    return w, s, gs


@pytest.mark.parametrize("num_tokens", [1, 7, 32])
@torch.inference_mode()
def test_flint_amd_moe_bf16_matches_reference(
    tmp_path, dist_init, workspace_init, num_tokens: int
):
    vllm_config = _tiny_vllm_config(tmp_path)
    config = vllm_config.model_config.hf_config
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(42 + num_tokens)

    with set_current_vllm_config(vllm_config):
        moe = FlintSparseMoeBlock(
            config, quant_config=None, prefix="model.layers.0.mlp"
        )
    moe = moe.to(device=dev, dtype=torch.bfloat16)

    e, h, inter, s_inter, top_k = (
        config.num_experts,
        config.hidden_size,
        config.moe_intermediate_size,
        config.shared_expert_intermediate_size,
        config.num_experts_per_tok,
    )
    router_w = (torch.randn(e, h, device=dev, generator=gen) * 0.1).bfloat16()
    w13 = (torch.randn(e, 2 * inter, h, device=dev, generator=gen) * 0.05).bfloat16()
    w2 = (torch.randn(e, h, inter, device=dev, generator=gen) * 0.05).bfloat16()
    s_gu = (torch.randn(2 * s_inter, h, device=dev, generator=gen) * 0.05).bfloat16()
    s_down = (torch.randn(h, s_inter, device=dev, generator=gen) * 0.05).bfloat16()

    moe.gate.weight.copy_(router_w)
    moe.experts.routed_experts.w13_weight.copy_(w13)
    moe.experts.routed_experts.w2_weight.copy_(w2)
    moe.shared_expert.gate_up_proj.weight.copy_(s_gu)
    moe.shared_expert.down_proj.weight.copy_(s_down)
    moe.experts.routed_experts.quant_method.process_weights_after_loading(
        moe.experts.routed_experts
    )

    x = (torch.randn(num_tokens, h, device=dev, generator=gen) * 0.5).bfloat16()
    with set_forward_context(None, vllm_config, num_tokens=num_tokens):
        actual = moe(x)
    ref = _moe_fp32_reference(x, router_w, w13, w2, s_gu, s_down, top_k)

    rel_err = float((actual.float() - ref).norm() / ref.norm())
    assert rel_err < 2e-2, f"BF16 MoE relative error too high: {rel_err:.4e}"


@pytest.mark.parametrize("num_tokens", [1, 16])
@torch.inference_mode()
def test_flint_amd_moe_nvfp4_to_mxfp8_matches_reference(
    tmp_path, dist_init, workspace_init, num_tokens: int
):
    target = OnlineQuantizationConfig(
        QuantizationConfigArgs(linear="mxfp8", moe="mxfp8")
    )
    quant_config = _flint_gguf_quant_config(target)
    quant_config.packed_modules_mapping = FlintForCausalLM.packed_modules_mapping
    vllm_config = _tiny_vllm_config(tmp_path, quant_config=quant_config)
    config = vllm_config.model_config.hf_config
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(100 + num_tokens)

    with set_current_vllm_config(vllm_config):
        moe = FlintSparseMoeBlock(
            config, quant_config=quant_config, prefix="model.layers.0.mlp"
        )
    _materialize_meta_params(moe, dev)
    moe = moe.to(device=dev)

    e, h, inter, s_inter, top_k = (
        config.num_experts,
        config.hidden_size,
        config.moe_intermediate_size,
        config.shared_expert_intermediate_size,
        config.num_experts_per_tok,
    )
    router_w = (torch.randn(e, h, device=dev, generator=gen) * 0.1).bfloat16()
    w1_q, w1_s, w1_gs = _random_nvfp4((e, inter, h), gen)
    w3_q, w3_s, w3_gs = _random_nvfp4((e, inter, h), gen)
    w2_q, w2_s, w2_gs = _random_nvfp4((e, h, inter), gen)
    sg_q, sg_s, sg_gs = _random_nvfp4((s_inter, h), gen)
    su_q, su_s, su_gs = _random_nvfp4((s_inter, h), gen)
    sd_q, sd_s, sd_gs = _random_nvfp4((h, s_inter), gen)

    moe.gate.weight.copy_(router_w)
    routed = moe.experts.routed_experts
    routed.w13_weight.copy_(torch.cat([w1_q, w3_q], dim=1))
    routed.w13_weight_scale.copy_(torch.cat([w1_s, w3_s], dim=1))
    routed.w13_weight_scale_2.copy_(torch.stack([w1_gs, w3_gs], dim=1))
    routed.w2_weight.copy_(w2_q)
    routed.w2_weight_scale.copy_(w2_s)
    routed.w2_weight_scale_2.copy_(w2_gs)

    s_gu_layer = moe.shared_expert.gate_up_proj
    s_gu_layer.weight.copy_(torch.cat([sg_q, su_q], dim=0))
    s_gu_layer.weight_scale.copy_(torch.cat([sg_s, su_s], dim=0))
    s_gu_layer.weight_scale_2.copy_(torch.cat([sg_gs, su_gs], dim=0))

    s_d_layer = moe.shared_expert.down_proj
    s_d_layer.weight.copy_(sd_q)
    s_d_layer.weight_scale.copy_(sd_s)
    s_d_layer.weight_scale_2.copy_(sd_gs)

    routed.quant_method.process_weights_after_loading(routed)
    s_gu_layer.quant_method.process_weights_after_loading(s_gu_layer)
    s_d_layer.quant_method.process_weights_after_loading(s_d_layer)

    w13_ref = torch.stack(
        [
            torch.cat(
                [
                    dequantize_nvfp4(w1_q[i], w1_s[i], w1_gs[i]),
                    dequantize_nvfp4(w3_q[i], w3_s[i], w3_gs[i]),
                ],
                dim=0,
            )
            for i in range(e)
        ]
    )
    w2_ref = torch.stack(
        [dequantize_nvfp4(w2_q[i], w2_s[i], w2_gs[i]) for i in range(e)]
    )
    s_gu_ref = torch.cat(
        [
            dequantize_nvfp4(sg_q, sg_s, sg_gs.squeeze()),
            dequantize_nvfp4(su_q, su_s, su_gs.squeeze()),
        ],
        dim=0,
    )
    s_d_ref = dequantize_nvfp4(sd_q, sd_s, sd_gs.squeeze())

    x = (torch.randn(num_tokens, h, device=dev, generator=gen) * 0.5).bfloat16()
    with set_forward_context(None, vllm_config, num_tokens=num_tokens):
        actual = moe(x)
    ref = _moe_fp32_reference(x, router_w, w13_ref, w2_ref, s_gu_ref, s_d_ref, top_k)

    rel_err = float((actual.float() - ref).norm() / ref.norm())
    assert rel_err < 1.2e-1, f"NVFP4->MXFP8 MoE relative error too high: {rel_err:.4e}"


def test_flint_gguf_constructor_wires_mxfp8_and_exclusions(
    tmp_path, dist_init, monkeypatch
):
    monkeypatch.setattr(flint_amd_model, "find_gguf_file", lambda *args: "flint.gguf")
    target = OnlineQuantizationConfig(
        QuantizationConfigArgs(linear="mxfp8", moe="mxfp8")
    )
    vllm_config = _tiny_vllm_config(tmp_path, quant_config=target)

    with set_current_vllm_config(vllm_config):
        model = FlintForCausalLM(vllm_config=vllm_config)
    layer = model.model.layers[0]
    source = model.quant_config

    assert isinstance(source, ModelOptNvFp4Config)
    assert source.online_quantization_config is target
    assert source.exclude_modules == ["model.embed_tokens", "*.gate", "lm_head"]
    assert isinstance(layer.self_attn.o_proj.quant_method, Mxfp8OnlineLinearMethod)
    assert isinstance(
        layer.mlp.experts.routed_experts.quant_method, Mxfp8OnlineMoEMethod
    )
    assert isinstance(layer.mlp.gate.quant_method, UnquantizedLinearMethod)
    assert isinstance(model.lm_head.quant_method, UnquantizedLinearMethod)

    weights = list(
        model._prepare_gguf_weights(
            [
                ("lm_head.weight_scale_2", torch.tensor(4.0)),
                ("model.weight", torch.ones(1)),
            ]
        )
    )
    assert model.logits_processor.scale == 4.0
    assert len(weights) == 1
    assert weights[0][0] == "model.weight"
    torch.testing.assert_close(weights[0][1], torch.ones(1))


@pytest.mark.parametrize(
    "wrong_target",
    [
        OnlineQuantizationConfig(QuantizationConfigArgs(linear="fp8_per_tensor")),
        OnlineQuantizationConfig(
            QuantizationConfigArgs(linear="mxfp8", moe="fp8_per_tensor")
        ),
    ],
)
def test_flint_gguf_requires_mxfp8_online_target(wrong_target):
    with pytest.raises(ValueError, match="requires online MXFP8 conversion"):
        _flint_gguf_quant_config(wrong_target)


def test_flint_gguf_wraps_mxfp8_target():
    target = OnlineQuantizationConfig(
        QuantizationConfigArgs(linear="mxfp8", moe="mxfp8")
    )

    source = _flint_gguf_quant_config(target)
    assert isinstance(source, ModelOptNvFp4Config)
    assert source.online_quantization_config is target
    assert source.exclude_modules == ["model.embed_tokens", "*.gate", "lm_head"]
    assert target.args.linear is not None
    assert target.args.linear.weight == kMxfp8Static
    assert target.args.moe is not None
    assert target.args.moe.weight == kMxfp8Static
