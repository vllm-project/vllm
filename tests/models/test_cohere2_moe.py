# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Construction tests for Cohere2Moe swiglu_limit plumbing.

These do not need a GPU. Heavy linear / attention / MoE kernels and the
CustomOp activations are stubbed so the test only checks which activation
and FusedMoEFactory kwargs the model definition constructs.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import (
    Cohere2Config,
    Cohere2MoeConfig,
    CohereCompassConfig,
    CohereConfig,
)

from vllm.config import DeviceConfig, LoadConfig, ModelConfig, VllmConfig
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.models import cohere2_moe as cohere


class _DummyLinear(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


class _DummyMoE(nn.Module):
    pass


class _DummyAttention(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


class _PlainActivation(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


class _ClampActivation(nn.Module):
    def __init__(self, swiglu_limit, alpha=1.0, beta=0.0, **kwargs):
        super().__init__()
        self.swiglu_limit = swiglu_limit
        self.alpha = alpha
        self.beta = beta


def _base_config(**overrides):
    cfg = dict(
        hidden_size=8,
        intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        norm_topk_prob=True,
        mlp_layer_types=["dense"],
        layer_norm_eps=1e-5,
        max_position_embeddings=32,
        rope_parameters={"rope_theta": 10000, "rope_type": "default"},
        sliding_window=None,
        layer_types=["full_attention"],
    )
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


@pytest.fixture
def stub_heavy_ops(monkeypatch: pytest.MonkeyPatch):
    captured: dict = {}

    def fake_factory(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return _DummyMoE()

    monkeypatch.setattr(cohere, "MergedColumnParallelLinear", _DummyLinear)
    monkeypatch.setattr(cohere, "RowParallelLinear", _DummyLinear)
    monkeypatch.setattr(cohere, "QKVParallelLinear", _DummyLinear)
    monkeypatch.setattr(cohere, "GateLinear", _DummyLinear)
    monkeypatch.setattr(cohere, "Attention", _DummyAttention)
    monkeypatch.setattr(cohere, "get_rope", lambda *args, **kwargs: object())
    monkeypatch.setattr(cohere, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(cohere, "FusedMoEFactory", fake_factory)
    monkeypatch.setattr(cohere, "SiluAndMul", _PlainActivation)
    monkeypatch.setattr(cohere, "SiluAndMulWithClamp", _ClampActivation)
    return captured


def test_mlp_without_swiglu_limit_uses_silu_and_mul(stub_heavy_ops):
    mlp = cohere.Cohere2MoeMLP(_base_config())
    assert isinstance(mlp.act_fn, _PlainActivation)
    assert mlp.swiglu_limit is None


def test_mlp_with_swiglu_limit_uses_clamped_silu(stub_heavy_ops):
    mlp = cohere.Cohere2MoeMLP(_base_config(), swiglu_limit=7.0)
    assert isinstance(mlp.act_fn, _ClampActivation)
    assert mlp.act_fn.swiglu_limit == 7.0
    assert mlp.act_fn.alpha == 1.0
    assert mlp.act_fn.beta == 0.0


def test_moe_without_swiglu_limit_forwards_none(stub_heavy_ops):
    captured = stub_heavy_ops
    block = cohere.Cohere2Moe(_base_config())
    assert captured["swiglu_limit"] is None
    assert block.shared_experts is not None
    assert isinstance(block.shared_experts.act_fn, _PlainActivation)


def test_moe_with_swiglu_limit_reaches_factory_and_shared_mlp(stub_heavy_ops):
    captured = stub_heavy_ops
    block = cohere.Cohere2Moe(_base_config(swiglu_limit=7.0))
    assert captured["swiglu_limit"] == 7.0
    assert block.shared_experts is not None
    assert isinstance(block.shared_experts.act_fn, _ClampActivation)
    assert block.shared_experts.act_fn.swiglu_limit == 7.0


def test_dense_decoder_layer_without_swiglu_limit(stub_heavy_ops):
    layer = cohere.Cohere2MoeDecoderLayer(
        _base_config(),
        prefix="model.layers.0",
    )
    assert isinstance(layer.mlp.act_fn, _PlainActivation)


def test_dense_decoder_layer_with_swiglu_limit(stub_heavy_ops):
    layer = cohere.Cohere2MoeDecoderLayer(
        _base_config(swiglu_limit=7.0),
        prefix="model.layers.0",
    )
    assert isinstance(layer.mlp.act_fn, _ClampActivation)
    assert layer.mlp.act_fn.swiglu_limit == 7.0


def test_sparse_decoder_layer_forwards_limit_to_fused_moe(stub_heavy_ops):
    captured = stub_heavy_ops
    layer = cohere.Cohere2MoeDecoderLayer(
        _base_config(swiglu_limit=7.0, mlp_layer_types=["sparse"]),
        prefix="model.layers.0",
    )
    assert captured["swiglu_limit"] == 7.0
    assert isinstance(layer.mlp.shared_experts.act_fn, _ClampActivation)


@pytest.mark.cpu_test
@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize(
    ("arch", "config_cls"),
    [
        ("CohereForCausalLM", CohereConfig),
        ("Cohere2ForCausalLM", Cohere2Config),
        ("Cohere2MoeForCausalLM", Cohere2MoeConfig),
    ],
)
@pytest.mark.parametrize(
    ("tie_word_embeddings", "has_lm_head", "expected_scale"),
    [
        pytest.param(False, True, 2.0, id="untied"),
        pytest.param(True, True, 2.0, id="checkpoint-overrides-tied"),
        pytest.param(True, False, 1.0, id="tied"),
    ],
)
def test_cohere_lm_head_loading_and_tying(
    tmp_path: Path,
    arch: str,
    config_cls: type,
    tie_word_embeddings: bool,
    has_lm_head: bool,
    expected_scale: float,
) -> None:
    """Cohere models must load an independent `lm_head` instead of dropping it."""
    vocab_size = 16
    hidden_size = 4
    kwargs: dict = dict(
        architectures=[arch],
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=8,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
        tie_word_embeddings=tie_word_embeddings,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
    )
    if config_cls is not CohereConfig:
        kwargs["layer_types"] = []
    if config_cls is Cohere2MoeConfig:
        kwargs["mlp_layer_types"] = []

    hf_config = config_cls(**kwargs)
    hf_config.save_pretrained(tmp_path)

    tensors = {
        "model.embed_tokens.weight": torch.full((vocab_size, hidden_size), 1.0),
        "model.norm.weight": torch.ones(hidden_size),
    }
    if has_lm_head:
        tensors["lm_head.weight"] = torch.full((vocab_size, hidden_size), 2.0)
    save_file(tensors, str(tmp_path / "model.safetensors"))

    model_config = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float32",
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device="cpu"),
        load_config=LoadConfig(),
    )
    model = get_model(vllm_config=vllm_config)

    logits = model.compute_logits(torch.ones((1, hidden_size), dtype=torch.float32))
    assert logits is not None
    expected = torch.full(
        (1, vocab_size),
        expected_scale * hidden_size * hf_config.logit_scale,
    )
    assert torch.allclose(logits, expected)
    assert (model.lm_head.weight is model.model.embed_tokens.weight) is (
        not has_lm_head
    )


@pytest.mark.cpu_test
@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_cohere_compass_lm_head_loading_and_tying(
    tmp_path: Path, tie_word_embeddings: bool
) -> None:
    """Compass remaps `lm_head.` and `model.language_model.` checkpoint keys."""
    vocab_size = 16
    hidden_size = 4
    hf_config = CohereCompassConfig(
        architectures=["CohereCompassForConditionalGeneration"],
        text_config=dict(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=8,
            num_hidden_layers=0,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=hidden_size,
            layer_types=[],
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=None,
            eos_token_id=None,
            pad_token_id=None,
        ),
        vision_config=dict(
            depth=0,
            hidden_size=hidden_size,
            intermediate_size=8,
            num_heads=1,
            out_hidden_size=hidden_size,
            num_position_embeddings=4,
            deepstack_visual_indexes=[],
        ),
        tie_word_embeddings=tie_word_embeddings,
    )
    hf_config.save_pretrained(tmp_path)

    visual_shapes = {
        "patch_embed.proj.weight": (hidden_size, 3, 2, 16, 16),
        "patch_embed.proj.bias": (hidden_size,),
        "pos_embed.weight": (4, hidden_size),
        "merger.norm.weight": (hidden_size,),
        "merger.norm.bias": (hidden_size,),
    }
    tensors = {f"model.visual.{k}": torch.zeros(v) for k, v in visual_shapes.items()}
    tensors["model.language_model.embed_tokens.weight"] = torch.full(
        (vocab_size, hidden_size), 1.0
    )
    tensors["model.language_model.norm.weight"] = torch.ones(hidden_size)
    if not tie_word_embeddings:
        tensors["lm_head.weight"] = torch.full((vocab_size, hidden_size), 2.0)
    save_file(tensors, str(tmp_path / "model.safetensors"))

    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, dtype="float32"
        ),
        device_config=DeviceConfig(device="cpu"),
        load_config=LoadConfig(),
    )
    model = get_model(vllm_config=vllm_config)

    logits = model.compute_logits(torch.ones((1, hidden_size), dtype=torch.float32))
    assert logits is not None
    expected_scale = 1.0 if tie_word_embeddings else 2.0
    assert torch.allclose(
        logits, torch.full((1, vocab_size), expected_scale * hidden_size)
    )
    language_model = model.language_model
    assert (
        language_model.lm_head.weight is language_model.model.embed_tokens.weight
    ) is tie_word_embeddings
