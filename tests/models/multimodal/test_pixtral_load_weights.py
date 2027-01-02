# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HF-format Pixtral checkpoints load the same weights as Mistral format.

A tiny on-disk `params.json` plus safetensors is loaded through
`ModelConfig` and `DefaultModelLoader`. `vllm_runner` is not used:
text generation does not read the vision tensors this bug corrupts, and an
image prompt needs a Mistral tokenizer and processor that this synthetic
checkpoint does not ship.
"""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from vllm.config import (
    CompilationConfig,
    LoadConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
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

_Q_PROJ = "vision_tower.transformer.layers.0.attention.q_proj.weight"


def _permute_for_rope(weight: torch.Tensor, num_heads: int) -> torch.Tensor:
    """HF `permute_for_rope`: interleaved rows to rotate-half rows."""
    rows, cols = weight.shape
    return (
        weight.view(num_heads, rows // num_heads // 2, 2, cols)
        .transpose(1, 2)
        .reshape(rows, cols)
    )


def _params() -> dict:
    return {
        "dim": _TEXT_HIDDEN,
        "n_layers": 1,
        "head_dim": _HEAD_DIM,
        "hidden_dim": _TEXT_INTERMEDIATE,
        "n_heads": _TEXT_HEADS,
        "n_kv_heads": _TEXT_KV_HEADS,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": _VOCAB,
        "max_position_embeddings": 32,
        "vision_encoder": {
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
        },
    }


def _native_and_hf_checkpoints() -> tuple[
    dict[str, torch.Tensor], dict[str, torch.Tensor]
]:
    gen = torch.Generator().manual_seed(0)
    vision_q = torch.randn(_VISION_HIDDEN, _VISION_HIDDEN, generator=gen)
    vision_k = torch.randn(_VISION_HIDDEN, _VISION_HIDDEN, generator=gen)
    text_q = torch.randn(_TEXT_HEADS * _HEAD_DIM, _TEXT_HIDDEN, generator=gen)
    text_k = torch.randn(_TEXT_KV_HEADS * _HEAD_DIM, _TEXT_HIDDEN, generator=gen)

    shared = {
        "vision_encoder.transformer.layers.0.attention.wv.weight": torch.randn(
            _VISION_HIDDEN, _VISION_HIDDEN, generator=gen
        ),
        "vision_encoder.transformer.layers.0.attention.wo.weight": torch.randn(
            _VISION_HIDDEN, _VISION_HIDDEN, generator=gen
        ),
        "vision_encoder.transformer.layers.0.feed_forward.w1.weight": torch.randn(
            _VISION_INTERMEDIATE, _VISION_HIDDEN, generator=gen
        ),
        "vision_encoder.transformer.layers.0.feed_forward.w3.weight": torch.randn(
            _VISION_INTERMEDIATE, _VISION_HIDDEN, generator=gen
        ),
        "vision_encoder.transformer.layers.0.feed_forward.w2.weight": torch.randn(
            _VISION_HIDDEN, _VISION_INTERMEDIATE, generator=gen
        ),
        "vision_encoder.transformer.layers.0.attention_norm.weight": torch.randn(
            _VISION_HIDDEN, generator=gen
        ),
        "vision_encoder.transformer.layers.0.ffn_norm.weight": torch.randn(
            _VISION_HIDDEN, generator=gen
        ),
        "vision_encoder.ln_pre.weight": torch.randn(_VISION_HIDDEN, generator=gen),
        "vision_encoder.patch_conv.weight": torch.randn(
            _VISION_HIDDEN, 3, _PATCH, _PATCH, generator=gen
        ),
        "vision_language_adapter.w_in.weight": torch.randn(
            _TEXT_HIDDEN, _VISION_HIDDEN, generator=gen
        ),
        "vision_language_adapter.w_out.weight": torch.randn(
            _TEXT_HIDDEN, _TEXT_HIDDEN, generator=gen
        ),
        "pre_mm_projector_norm.weight": torch.randn(_VISION_HIDDEN, generator=gen),
        "patch_merger.merging_layer.weight": torch.randn(
            _VISION_HIDDEN, _VISION_HIDDEN * _MERGE**2, generator=gen
        ),
        "layers.0.attention.wv.weight": torch.randn(
            _TEXT_KV_HEADS * _HEAD_DIM, _TEXT_HIDDEN, generator=gen
        ),
        "layers.0.attention.wo.weight": torch.randn(
            _TEXT_HIDDEN, _TEXT_HIDDEN, generator=gen
        ),
        "layers.0.feed_forward.w1.weight": torch.randn(
            _TEXT_INTERMEDIATE, _TEXT_HIDDEN, generator=gen
        ),
        "layers.0.feed_forward.w3.weight": torch.randn(
            _TEXT_INTERMEDIATE, _TEXT_HIDDEN, generator=gen
        ),
        "layers.0.feed_forward.w2.weight": torch.randn(
            _TEXT_HIDDEN, _TEXT_INTERMEDIATE, generator=gen
        ),
        "layers.0.attention_norm.weight": torch.randn(_TEXT_HIDDEN, generator=gen),
        "layers.0.ffn_norm.weight": torch.randn(_TEXT_HIDDEN, generator=gen),
        "tok_embeddings.weight": torch.randn(_VOCAB, _TEXT_HIDDEN, generator=gen),
        "norm.weight": torch.randn(_TEXT_HIDDEN, generator=gen),
        "output.weight": torch.randn(_VOCAB, _TEXT_HIDDEN, generator=gen),
    }
    native = {
        "vision_encoder.transformer.layers.0.attention.wq.weight": vision_q,
        "vision_encoder.transformer.layers.0.attention.wk.weight": vision_k,
        "layers.0.attention.wq.weight": text_q,
        "layers.0.attention.wk.weight": text_k,
        **shared,
    }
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
    hf = {
        "vision_tower.transformer.layers.0.attention.q_proj.weight": _permute_for_rope(
            vision_q, _VISION_HEADS
        ),
        "vision_tower.transformer.layers.0.attention.k_proj.weight": _permute_for_rope(
            vision_k, _VISION_HEADS
        ),
        "language_model.model.layers.0.self_attn.q_proj.weight": _permute_for_rope(
            text_q, _TEXT_HEADS
        ),
        "language_model.model.layers.0.self_attn.k_proj.weight": _permute_for_rope(
            text_k, _TEXT_KV_HEADS
        ),
    }
    hf.update({hf_rename[name]: tensor for name, tensor in shared.items()})
    return native, hf


def _state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu().clone() for name, param in model.named_parameters()
    }


def _build(
    path: Path, weights: dict[str, torch.Tensor], load_format: str
) -> tuple[PixtralForConditionalGeneration, VllmConfig]:
    path.mkdir(parents=True, exist_ok=True)
    (path / "params.json").write_text(json.dumps(_params()))
    filename = (
        "consolidated.safetensors" if load_format == "mistral" else "model.safetensors"
    )
    save_file(weights, path / filename)
    model_config = ModelConfig(
        model=str(path),
        skip_tokenizer_init=True,
        config_format="mistral",
        dtype="float32",
        max_model_len=32,
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        load_config=LoadConfig(load_format=load_format),
        compilation_config=CompilationConfig(mode=0, custom_ops=["none"]),
    )
    with set_current_vllm_config(vllm_config):
        model = PixtralForConditionalGeneration(vllm_config=vllm_config)
    return model, vllm_config


def _load(
    path: Path, weights: dict[str, torch.Tensor], load_format: str
) -> PixtralForConditionalGeneration:
    model, vllm_config = _build(path, weights, load_format)
    with set_current_vllm_config(vllm_config):
        DefaultModelLoader(vllm_config.load_config).load_weights(
            model, vllm_config.model_config
        )
    return model


@pytest.mark.core_model
def test_hf_format_matches_mistral_format(dist_init, tmp_path: Path) -> None:
    native, hf = _native_and_hf_checkpoints()
    mistral_model = _load(tmp_path / "mistral", native, "mistral")
    hf_model = _load(tmp_path / "hf", hf, "safetensors")

    mistral_state = _state(mistral_model)
    hf_state = _state(hf_model)
    assert mistral_state.keys() == hf_state.keys()
    for name, mistral_weight in mistral_state.items():
        assert torch.equal(hf_state[name], mistral_weight), name
    assert "vision_language_adapter.w_in.weight" in hf_state
    assert "vision_language_adapter.w_out.weight" in hf_state
    assert "pre_mm_projector_norm.weight" in hf_state
    assert "patch_merger.merging_layer.weight" in hf_state


@pytest.mark.core_model
def test_missing_hf_projector_weight_is_left_at_init(dist_init, tmp_path: Path) -> None:
    """An omitted HF projector tensor is not copied into `w_in`."""
    _, hf = _native_and_hf_checkpoints()
    del hf["multi_modal_projector.linear_1.weight"]
    model, vllm_config = _build(tmp_path, hf, "safetensors")
    with torch.no_grad():
        model.vision_language_adapter.w_in.weight.fill_(1.25)
        model.vision_language_adapter.w_out.weight.fill_(1.25)
    with set_current_vllm_config(vllm_config):
        DefaultModelLoader(vllm_config.load_config).load_weights(
            model, vllm_config.model_config
        )

    assert torch.equal(
        model.vision_language_adapter.w_in.weight,
        torch.full_like(model.vision_language_adapter.w_in.weight, 1.25),
    )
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
def test_unmapped_pixtral_weight_is_rejected(
    dist_init, tmp_path: Path, checkpoint_name: str
) -> None:
    with pytest.raises(ValueError, match="Unrecognized Pixtral checkpoint weight"):
        _load(tmp_path, {checkpoint_name: torch.randn(4, 4)}, "safetensors")


@pytest.mark.core_model
def test_hf_vision_qk_weight_with_odd_head_dim_is_rejected(
    dist_init, tmp_path: Path
) -> None:
    weight = torch.randn(_VISION_HEADS * 5, _VISION_HIDDEN)
    with pytest.raises(ValueError, match="Cannot invert HF RoPE layout"):
        _load(tmp_path, {_Q_PROJ: weight}, "safetensors")


@pytest.mark.core_model
@pytest.mark.parametrize("shape", [(32,), (4, 8, 32)], ids=["ndim1", "ndim3"])
def test_hf_vision_qk_weight_with_unexpected_ndim_is_rejected(
    dist_init, tmp_path: Path, shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="Cannot invert HF RoPE layout"):
        _load(tmp_path, {_Q_PROJ: torch.randn(*shape)}, "safetensors")


@pytest.mark.core_model
@pytest.mark.parametrize("suffix", ["bias", "weight_scale"])
def test_hf_vision_qk_non_weight_tensor_is_not_a_layout_error(
    dist_init, tmp_path: Path, suffix: str
) -> None:
    name = f"vision_tower.transformer.layers.0.attention.q_proj.{suffix}"
    with pytest.raises(ValueError, match="Unrecognized Pixtral checkpoint weight"):
        _load(tmp_path, {name: torch.randn(_VISION_HIDDEN)}, "safetensors")
