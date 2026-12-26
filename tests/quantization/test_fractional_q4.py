# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for CUDA fractional_q4 quantization via Humming."""

import pytest
import torch

from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.fractional_q4 import (
    FractionalQ4Config,
    FractionalQ4LinearMethod,
    dequantize_fractional_q4,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming


def _make_packed_q4(
    n: int, k: int, group_size: int = 256, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(42)
    packed = torch.randint(
        0, 256, (n, k // 2), dtype=torch.uint8, device=device, generator=g
    )
    scale = (
        torch.empty((n, k // group_size), dtype=torch.float16, device=device)
        .uniform_(0.005, 0.05, generator=g)
    )
    offset = (
        torch.empty((n, k // group_size), dtype=torch.float16, device=device)
        .uniform_(-10.0, -5.0, generator=g)
    )
    return packed, scale, offset


def test_config_registration_and_validation():
    assert get_quantization_config("fractional_q4") is FractionalQ4Config
    cfg = FractionalQ4Config.from_config(
        {
            "quant_method": "fractional_q4",
            "format": "packed",
            "bits": 4,
            "group_size": 256,
        }
    )
    assert cfg.get_name() == "fractional_q4"
    assert cfg.bits == 4
    assert cfg.group_size == 256

    with pytest.raises(ValueError, match="4-bit"):
        FractionalQ4Config(bits=8)
    with pytest.raises(ValueError, match="group_size"):
        FractionalQ4Config(group_size=12)
    with pytest.raises(ValueError, match="packed"):
        FractionalQ4Config(weight_format="unpacked")


def test_vision_encoder_prefix_rejected():
    cfg = FractionalQ4Config(vision_encoder="int4_affine gs=32 + int8_symmetric gs=32")
    dummy = torch.nn.Linear(16, 16)
    with pytest.raises(NotImplementedError, match="language-model-only"):
        cfg.get_quant_method(dummy, "vision_encoder.layers.0.attn.q_proj")


def test_dequantize_matches_spec():
    packed, scale, offset = _make_packed_q4(16, 512, group_size=256, device="cpu")
    got = dequantize_fractional_q4(
        packed, scale, offset, group_size=256, dtype=torch.bfloat16
    )

    q_even = packed & 0x0F
    q_odd = packed >> 4
    q = torch.stack([q_even, q_odd], dim=-1).reshape(16, 512)
    ref = (
        (q.float().view(16, 2, 256) + offset.float()[..., None])
        * scale.float()[..., None]
    ).view(16, 512).to(torch.bfloat16)
    assert torch.equal(got, ref)


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not has_humming()
    or current_platform.get_device_capability() < (8, 0),
    reason="CUDA SM80+ with Humming required for fractional_q4 linear kernels",
)
@pytest.mark.parametrize("use_f16_accum", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2, 16, 128])
def test_linear_forward_matches_dequant(
    monkeypatch: pytest.MonkeyPatch,
    dist_init,
    use_f16_accum: bool,
    has_bias: bool,
    batch_size: int,
):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_HUMMING_USE_F16_ACCUM", use_f16_accum)
    n, k, group_size = 512, 1024, 256
    cfg = FractionalQ4Config(bits=4, group_size=group_size)
    layer = ReplicatedLinear(
        input_size=k,
        output_size=n,
        bias=has_bias,
        params_dtype=torch.bfloat16,
        quant_config=cfg,
        prefix="model.layers.0.mlp.down_proj",
    ).cuda()
    assert isinstance(layer.quant_method, FractionalQ4LinearMethod)

    packed, scale, offset = _make_packed_q4(n, k, group_size=group_size, device="cuda")
    layer.weight_packed.data.copy_(packed)
    layer.weight_scale.data.copy_(scale)
    layer.weight_offset.data.copy_(offset)
    bias = None
    if has_bias:
        bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.1
        layer.bias.data.copy_(bias)

    w_ref = dequantize_fractional_q4(packed, scale, offset, group_size, torch.bfloat16)
    layer.quant_method.process_weights_after_loading(layer)

    assert not hasattr(layer, "weight_packed")
    assert not hasattr(layer, "weight_scale")
    assert not hasattr(layer, "weight_offset")

    x = torch.randn(batch_size, k, dtype=torch.bfloat16, device="cuda") * 0.5
    out, _ = layer(x)
    ref = torch.nn.functional.linear(x, w_ref, bias)
    rel_err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    tol = 0.02 if use_f16_accum else 0.01
    assert rel_err < tol, f"rel_err={rel_err:.5f} >= {tol}"


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not has_humming()
    or current_platform.get_device_capability() < (8, 0),
    reason="CUDA SM80+ with Humming required for fractional_q4 kernels",
)
def test_merged_and_row_parallel_linear(dist_init):
    k, group_size = 512, 256
    cfg = FractionalQ4Config(bits=4, group_size=group_size)

    merged = MergedColumnParallelLinear(
        input_size=k,
        output_sizes=[256, 128, 128, 256],
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=cfg,
        prefix="model.layers.0.self_attn.qkv_proj",
    ).cuda()
    p_m, s_m, o_m = _make_packed_q4(768, k, group_size=group_size, device="cuda")
    merged.weight_packed.data.copy_(p_m)
    merged.weight_scale.data.copy_(s_m)
    merged.weight_offset.data.copy_(o_m)
    w_m = dequantize_fractional_q4(p_m, s_m, o_m, group_size, torch.bfloat16)
    merged.quant_method.process_weights_after_loading(merged)

    x = torch.randn(8, k, dtype=torch.bfloat16, device="cuda") * 0.5
    out_m, _ = merged(x)
    ref_m = torch.nn.functional.linear(x, w_m)
    assert ((out_m.float() - ref_m.float()).norm() / ref_m.float().norm()).item() < 0.01

    row = RowParallelLinear(
        input_size=512,
        output_size=256,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=cfg,
        prefix="model.layers.0.self_attn.o_proj",
    ).cuda()
    p_r, s_r, o_r = _make_packed_q4(256, 512, group_size=group_size, device="cuda")
    row.weight_packed.data.copy_(p_r)
    row.weight_scale.data.copy_(s_r)
    row.weight_offset.data.copy_(o_r)
    w_r = dequantize_fractional_q4(p_r, s_r, o_r, group_size, torch.bfloat16)
    row.quant_method.process_weights_after_loading(row)

    out_r, _ = row(x)
    ref_r = torch.nn.functional.linear(x, w_r)
    assert ((out_r.float() - ref_r.float()).norm() / ref_r.float().norm()).item() < 0.01


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not has_humming()
    or current_platform.get_device_capability() < (8, 0),
    reason="CUDA SM80+ with Humming required for fractional_q4 kernels",
)
def test_embedding_and_lm_head(dist_init):
    vocab_size, hidden_size, group_size = 512, 512, 256
    cfg = FractionalQ4Config(bits=4, group_size=group_size)

    emb = VocabParallelEmbedding(
        num_embeddings=vocab_size,
        embedding_dim=hidden_size,
        params_dtype=torch.bfloat16,
        quant_config=cfg,
        prefix="model.embed_tokens",
    ).cuda()
    packed, scale, offset = _make_packed_q4(
        vocab_size, hidden_size, group_size=group_size, device="cuda"
    )
    emb.weight_packed.data.copy_(packed)
    emb.weight_scale.data.copy_(scale)
    emb.weight_offset.data.copy_(offset)
    emb.quant_method.process_weights_after_loading(emb)
    assert hasattr(emb, "weight_packed")

    token_ids = torch.tensor([[0, 5, 127], [255, 511, 1]], device="cuda")
    got_emb = emb(token_ids)
    ref_table = dequantize_fractional_q4(
        packed, scale, offset, group_size, torch.bfloat16
    )
    assert torch.equal(got_emb, ref_table[token_ids])

    lm_head = ParallelLMHead(
        num_embeddings=vocab_size,
        embedding_dim=hidden_size,
        params_dtype=torch.bfloat16,
        quant_config=cfg,
        prefix="lm_head",
    ).cuda()
    lm_head.weight_packed.data.copy_(packed)
    lm_head.weight_scale.data.copy_(scale)
    lm_head.weight_offset.data.copy_(offset)
    lm_head.quant_method.process_weights_after_loading(lm_head)
    assert not hasattr(lm_head, "weight_packed")

    x = torch.randn(4, hidden_size, dtype=torch.bfloat16, device="cuda") * 0.5
    got_logits = lm_head.quant_method.apply(lm_head, x)
    ref_logits = torch.nn.functional.linear(x, ref_table)
    rel_err = (
        (got_logits.float() - ref_logits.float()).norm() / ref_logits.float().norm()
    ).item()
    assert rel_err < 0.01
