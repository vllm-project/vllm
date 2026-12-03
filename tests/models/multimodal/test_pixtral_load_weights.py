# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HF-format Pixtral checkpoints must match Mistral-format loads.

Synthetic weights only: projector / norm / patch-merger names, and the
rotate-half vision Q/K layout produced by ``permute_for_rope``.
"""

from dataclasses import MISSING, fields
from types import SimpleNamespace

import pytest
import torch
from pydantic.fields import FieldInfo
from transformers import LlamaConfig

from vllm.config import (
    CompilationConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.model_arch import ModelArchitectureConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.model_executor.models.pixtral import PixtralForConditionalGeneration

_VISION_HIDDEN = 32
_VISION_HEADS = 4
_VISION_INTERMEDIATE = 64
_TEXT_HIDDEN = 32
_TEXT_HEADS = 4
_TEXT_KV_HEADS = 2
_HEAD_DIM = 8
_TEXT_INTERMEDIATE = 64
_VOCAB = 32
_PATCH = 2
_MERGE = 2


def _permute_for_rope(weight: torch.Tensor, num_heads: int) -> torch.Tensor:
    """HF ``permute_for_rope``: interleaved rows to rotate-half rows."""
    rows, cols = weight.shape
    return (
        weight.view(num_heads, rows // num_heads // 2, 2, cols)
        .transpose(1, 2)
        .reshape(rows, cols)
    )


def _vision_config():
    return SimpleNamespace(
        to_dict=lambda: {
            "hidden_size": _VISION_HIDDEN,
            "num_channels": 3,
            "image_size": 8,
            "patch_size": _PATCH,
            "intermediate_size": _VISION_INTERMEDIATE,
            "num_hidden_layers": 1,
            "num_attention_heads": _VISION_HEADS,
            "rope_theta": 10000.0,
            "image_token_id": 10,
            "adapter_bias": False,
            "spatial_merge_size": _MERGE,
            "add_pre_mm_projector_layer_norm": True,
            "mm_projector_id": "patch_merge",
        }
    )


def _text_config() -> LlamaConfig:
    config = LlamaConfig(
        vocab_size=_VOCAB,
        hidden_size=_TEXT_HIDDEN,
        intermediate_size=_TEXT_INTERMEDIATE,
        num_hidden_layers=1,
        num_attention_heads=_TEXT_HEADS,
        num_key_value_heads=_TEXT_KV_HEADS,
        head_dim=_HEAD_DIM,
        max_position_embeddings=32,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        attention_bias=False,
        mlp_bias=False,
    )
    config.architectures = ["MistralForCausalLM"]
    return config


def _field_default(field):
    if field.default_factory is not MISSING:
        return field.default_factory()
    default = field.default
    if isinstance(default, FieldInfo):
        return default.default
    return default


def _model_config(hf_config, text_config) -> ModelConfig:
    """ModelConfig without downloading a checkpoint or running its post-init."""
    config = object.__new__(ModelConfig)
    for field in fields(ModelConfig):
        setattr(config, field.name, _field_default(field))
    config.model = "synthetic-pixtral"
    config.tokenizer = "synthetic-pixtral"
    config.max_model_len = 32
    config.hf_config = hf_config
    config.hf_text_config = text_config
    config.multimodal_config = MultiModalConfig()
    config.dtype = torch.float32
    config.runner_type = "generate"
    config.convert_type = "none"
    config.model_impl = "auto"
    config.trust_remote_code = False
    # Present before `get_model_arch_config` replaces it. That call asks
    # whether the model is MoE, which reads this object.
    config.model_arch_config = ModelArchitectureConfig(
        architectures=["MistralForCausalLM"],
        model_type="llama",
        text_model_type="llama",
        hidden_size=_TEXT_HIDDEN,
        total_num_hidden_layers=1,
        total_num_attention_heads=_TEXT_HEADS,
        head_size=_HEAD_DIM,
        vocab_size=_VOCAB,
        total_num_kv_heads=_TEXT_KV_HEADS,
        num_experts=0,
        num_experts_per_token=0,
        quantization_config=None,
        is_deepseek_mla=False,
        is_mm_prefix_lm=False,
        rswa_window=None,
        derived_max_model_len_and_key=(32.0, None),
    )
    config.is_submodel_config = False
    return config


def _build_model() -> PixtralForConditionalGeneration:
    text = _text_config()
    hf_config = SimpleNamespace(
        vision_config=_vision_config(),
        text_config=text,
        tie_word_embeddings=False,
        architectures=["PixtralForConditionalGeneration"],
        model_type="pixtral",
    )
    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(mode=0, custom_ops=["none"]),
    )
    vllm_config.model_config = _model_config(hf_config, text)
    with set_current_vllm_config(vllm_config):
        return PixtralForConditionalGeneration(vllm_config=vllm_config)


def _native_and_hf_checkpoints() -> tuple[
    list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]
]:
    torch.manual_seed(0)
    vision_q = torch.randn(_VISION_HIDDEN, _VISION_HIDDEN)
    vision_k = torch.randn(_VISION_HIDDEN, _VISION_HIDDEN)
    text_q = torch.randn(_TEXT_HEADS * _HEAD_DIM, _TEXT_HIDDEN)
    text_k = torch.randn(_TEXT_KV_HEADS * _HEAD_DIM, _TEXT_HIDDEN)

    shared = {
        "vision_encoder.transformer.layers.0.attention.wv.weight": torch.randn(
            _VISION_HIDDEN, _VISION_HIDDEN
        ),
        "vision_encoder.transformer.layers.0.attention.wo.weight": torch.randn(
            _VISION_HIDDEN, _VISION_HIDDEN
        ),
        "vision_encoder.transformer.layers.0.feed_forward.w1.weight": torch.randn(
            _VISION_INTERMEDIATE, _VISION_HIDDEN
        ),
        "vision_encoder.transformer.layers.0.feed_forward.w3.weight": torch.randn(
            _VISION_INTERMEDIATE, _VISION_HIDDEN
        ),
        "vision_encoder.transformer.layers.0.feed_forward.w2.weight": torch.randn(
            _VISION_HIDDEN, _VISION_INTERMEDIATE
        ),
        "vision_encoder.transformer.layers.0.attention_norm.weight": torch.randn(
            _VISION_HIDDEN
        ),
        "vision_encoder.transformer.layers.0.ffn_norm.weight": torch.randn(
            _VISION_HIDDEN
        ),
        "vision_encoder.ln_pre.weight": torch.randn(_VISION_HIDDEN),
        "vision_encoder.patch_conv.weight": torch.randn(
            _VISION_HIDDEN, 3, _PATCH, _PATCH
        ),
        "vision_language_adapter.w_in.weight": torch.randn(
            _TEXT_HIDDEN, _VISION_HIDDEN
        ),
        "vision_language_adapter.w_out.weight": torch.randn(_TEXT_HIDDEN, _TEXT_HIDDEN),
        "pre_mm_projector_norm.weight": torch.randn(_VISION_HIDDEN),
        "patch_merger.merging_layer.weight": torch.randn(
            _VISION_HIDDEN, _VISION_HIDDEN * _MERGE**2
        ),
        "layers.0.attention.wv.weight": torch.randn(
            _TEXT_KV_HEADS * _HEAD_DIM, _TEXT_HIDDEN
        ),
        "layers.0.attention.wo.weight": torch.randn(_TEXT_HIDDEN, _TEXT_HIDDEN),
        "layers.0.feed_forward.w1.weight": torch.randn(
            _TEXT_INTERMEDIATE, _TEXT_HIDDEN
        ),
        "layers.0.feed_forward.w3.weight": torch.randn(
            _TEXT_INTERMEDIATE, _TEXT_HIDDEN
        ),
        "layers.0.feed_forward.w2.weight": torch.randn(
            _TEXT_HIDDEN, _TEXT_INTERMEDIATE
        ),
        "layers.0.attention_norm.weight": torch.randn(_TEXT_HIDDEN),
        "layers.0.ffn_norm.weight": torch.randn(_TEXT_HIDDEN),
        "tok_embeddings.weight": torch.randn(_VOCAB, _TEXT_HIDDEN),
        "norm.weight": torch.randn(_TEXT_HIDDEN),
        "output.weight": torch.randn(_VOCAB, _TEXT_HIDDEN),
    }
    native = [
        ("vision_encoder.transformer.layers.0.attention.wq.weight", vision_q),
        ("vision_encoder.transformer.layers.0.attention.wk.weight", vision_k),
        ("layers.0.attention.wq.weight", text_q),
        ("layers.0.attention.wk.weight", text_k),
        *shared.items(),
    ]

    hf_rename = {
        "vision_encoder.transformer.layers.0.attention.wv.weight": (
            "vision_tower.transformer.layers.0.attention.v_proj.weight"
        ),
        "vision_encoder.transformer.layers.0.attention.wo.weight": (
            "vision_tower.transformer.layers.0.attention.o_proj.weight"
        ),
        "vision_encoder.transformer.layers.0.feed_forward.w1.weight": (
            "vision_tower.transformer.layers.0.feed_forward.gate_proj.weight"
        ),
        "vision_encoder.transformer.layers.0.feed_forward.w3.weight": (
            "vision_tower.transformer.layers.0.feed_forward.up_proj.weight"
        ),
        "vision_encoder.transformer.layers.0.feed_forward.w2.weight": (
            "vision_tower.transformer.layers.0.feed_forward.down_proj.weight"
        ),
        "vision_encoder.transformer.layers.0.attention_norm.weight": (
            "vision_tower.transformer.layers.0.attention_norm.weight"
        ),
        "vision_encoder.transformer.layers.0.ffn_norm.weight": (
            "vision_tower.transformer.layers.0.ffn_norm.weight"
        ),
        "vision_encoder.ln_pre.weight": "vision_tower.ln_pre.weight",
        "vision_encoder.patch_conv.weight": "vision_tower.patch_conv.weight",
        "vision_language_adapter.w_in.weight": "multi_modal_projector.linear_1.weight",
        "vision_language_adapter.w_out.weight": "multi_modal_projector.linear_2.weight",
        "pre_mm_projector_norm.weight": "multi_modal_projector.norm.weight",
        "patch_merger.merging_layer.weight": (
            "multi_modal_projector.patch_merger.merging_layer.weight"
        ),
        "layers.0.attention.wv.weight": (
            "language_model.model.layers.0.self_attn.v_proj.weight"
        ),
        "layers.0.attention.wo.weight": (
            "language_model.model.layers.0.self_attn.o_proj.weight"
        ),
        "layers.0.feed_forward.w1.weight": (
            "language_model.model.layers.0.mlp.gate_proj.weight"
        ),
        "layers.0.feed_forward.w3.weight": (
            "language_model.model.layers.0.mlp.up_proj.weight"
        ),
        "layers.0.feed_forward.w2.weight": (
            "language_model.model.layers.0.mlp.down_proj.weight"
        ),
        "layers.0.attention_norm.weight": (
            "language_model.model.layers.0.input_layernorm.weight"
        ),
        "layers.0.ffn_norm.weight": (
            "language_model.model.layers.0.post_attention_layernorm.weight"
        ),
        "tok_embeddings.weight": "language_model.model.embed_tokens.weight",
        "norm.weight": "language_model.model.norm.weight",
        "output.weight": "language_model.lm_head.weight",
    }
    hf = [
        (
            "vision_tower.transformer.layers.0.attention.q_proj.weight",
            _permute_for_rope(vision_q, _VISION_HEADS),
        ),
        (
            "vision_tower.transformer.layers.0.attention.k_proj.weight",
            _permute_for_rope(vision_k, _VISION_HEADS),
        ),
        (
            "language_model.model.layers.0.self_attn.q_proj.weight",
            _permute_for_rope(text_q, _TEXT_HEADS),
        ),
        (
            "language_model.model.layers.0.self_attn.k_proj.weight",
            _permute_for_rope(text_k, _TEXT_KV_HEADS),
        ),
    ]
    hf.extend((hf_rename[name], tensor) for name, tensor in shared.items())
    return native, hf


def _state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu().clone() for name, param in model.named_parameters()
    }


@pytest.mark.core_model
def test_hf_format_matches_mistral_format(dist_init) -> None:
    native, hf = _native_and_hf_checkpoints()
    mistral_model = _build_model()
    hf_model = _build_model()

    mistral_loaded = mistral_model.load_weights(native)
    hf_loaded = hf_model.load_weights(hf)

    mistral_state = _state(mistral_model)
    hf_state = _state(hf_model)
    assert mistral_state.keys() == hf_state.keys()
    for name, mistral_weight in mistral_state.items():
        assert torch.equal(hf_state[name], mistral_weight), name

    mistral_names = set(mistral_state)
    assert mistral_loaded == mistral_names
    assert hf_loaded == set(hf_state)


@pytest.mark.core_model
def test_missing_hf_projector_weight_is_reported(dist_init) -> None:
    _, hf = _native_and_hf_checkpoints()
    model = _build_model()
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(1.25)
    skipped = "multi_modal_projector.linear_1.weight"
    loaded = model.load_weights((name, w) for name, w in hf if name != skipped)

    assert loaded is not None
    assert "vision_language_adapter.w_in.weight" not in loaded
    assert torch.equal(
        model.vision_language_adapter.w_in.weight,
        torch.full_like(model.vision_language_adapter.w_in.weight, 1.25),
    )
    # The sibling projection was mapped.
    assert "vision_language_adapter.w_out.weight" in loaded
    assert not torch.equal(
        model.vision_language_adapter.w_out.weight,
        torch.full_like(model.vision_language_adapter.w_out.weight, 1.25),
    )


@pytest.mark.core_model
@pytest.mark.parametrize(
    "checkpoint_name",
    [
        "multi_modal_projector.not_a_real_layer.weight",
        "vision_tower.transformer.layers.0.attention.q_proj.extra",
    ],
)
def test_unmapped_pixtral_weight_is_rejected(dist_init, checkpoint_name: str) -> None:
    model = _build_model()
    weight = torch.randn(4, 4)
    with pytest.raises(ValueError, match="Unrecognized Pixtral checkpoint weight"):
        model.load_weights([(checkpoint_name, weight)])


@pytest.mark.core_model
def test_hf_vision_qk_weight_with_odd_head_dim_is_rejected(dist_init) -> None:
    model = _build_model()
    # 2D q_proj.weight whose rows do not form an even head dim.
    weight = torch.randn(_VISION_HEADS * 5, _VISION_HIDDEN)
    name = "vision_tower.transformer.layers.0.attention.q_proj.weight"
    with pytest.raises(ValueError, match="Cannot invert HF RoPE layout"):
        model.load_weights([(name, weight)])
