# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer layout rules and MTP weight selection of the EXAONE family (no GPU
needed)."""

import pytest
from transformers import Exaone4_5_Config, Exaone4Config, ExaoneMoeConfig

from vllm.models.exaone.config import (
    ExaoneAttentionLayout,
    get_attention_layout,
    get_num_mtp_layers,
    get_swiglu_limit,
    is_sparse_mlp_layer,
    maybe_convert_to_mtp_config,
)

SLIDING = ExaoneAttentionLayout(sliding_window=128, use_rope=True)
NOPE = ExaoneAttentionLayout(sliding_window=None, use_rope=False)
ROPE = ExaoneAttentionLayout(sliding_window=None, use_rope=True)


def _k_exaone(**kwargs) -> ExaoneMoeConfig:
    """Shaped like K-EXAONE 2.0: LLLG layers with per-layer windows."""
    config = ExaoneMoeConfig(
        num_hidden_layers=4,
        layer_types=["sliding_attention"] * 3 + ["full_attention"],
        sliding_window=128,
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
    )
    config.sliding_windows = [128, 128, 128, 0]
    config.mtp_layer_types = ["full_attention"]
    config.mtp_sliding_windows = [0]
    config.num_nextn_predict_layers = 1
    config.update(kwargs)
    return config


def test_hybrid_layers_slide_with_rope_and_full_layers_are_nope():
    config = _k_exaone()
    layouts = [get_attention_layout(config, i) for i in range(4)]
    assert layouts == [SLIDING, SLIDING, SLIDING, NOPE]


def test_mtp_layer_follows_mtp_layout_and_always_uses_rope():
    assert get_attention_layout(_k_exaone(), 0, is_mtp=True) == ROPE


def test_mtp_layer_without_mtp_fields_follows_main_layer():
    # Configs published before K-EXAONE 2.0 carry neither `mtp_*` lists nor
    # per-layer `sliding_windows`.
    config = _k_exaone()
    del config.mtp_layer_types, config.mtp_sliding_windows, config.sliding_windows
    assert get_attention_layout(config, 0, is_mtp=True) == SLIDING


def test_full_attention_only_models_use_rope_everywhere():
    # Shaped like EXAONE-4.0-1.2B.
    config = Exaone4Config(
        num_hidden_layers=4, sliding_window=None, layer_types=["full_attention"] * 4
    )
    assert [get_attention_layout(config, i) for i in range(4)] == [ROPE] * 4


def test_unknown_layer_type_is_rejected():
    config = _k_exaone(layer_types=["sparse_attention"] * 4)
    with pytest.raises(NotImplementedError, match="sparse_attention"):
        get_attention_layout(config, 0)


def test_sliding_layer_without_window_is_rejected():
    config = _k_exaone()
    config.sliding_windows = [0, 128, 128, 0]
    with pytest.raises(ValueError, match="window size"):
        get_attention_layout(config, 0)


def test_swiglu_limit_and_moe_placement():
    config = _k_exaone()
    config.swiglu_limits = [0.0, 7.0, 0.0, 7.0]
    assert [get_swiglu_limit(config, i) for i in range(4)] == [None, 7.0, None, 7.0]
    assert [is_sparse_mlp_layer(config, i) for i in range(4)] == [
        False,
        True,
        True,
        True,
    ]
    assert not is_sparse_mlp_layer(config, 1, is_mtp=True)


@pytest.mark.parametrize(
    ("config", "mtp_type", "architecture"),
    [
        (_k_exaone(), "exaone_moe_mtp", "ExaoneMoeMTP"),
        (
            Exaone4_5_Config(
                text_config={"model_type": "exaone4", "num_nextn_predict_layers": 1}
            ),
            "exaone4_5_mtp",
            "Exaone4_5_MTP",
        ),
    ],
)
def test_mtp_draft_config(config, mtp_type, architecture):
    assert maybe_convert_to_mtp_config(config)
    assert config.model_type == mtp_type
    assert config.architectures == [architecture]
    # EXAONE 4.5 keeps the MTP layer count in its text config.
    assert config.n_predict == get_num_mtp_layers(config) == 1
    # Converting an MTP config again is a no-op.
    assert maybe_convert_to_mtp_config(config)
    assert config.model_type == mtp_type


def test_mtp_draft_config_ignores_other_families():
    config = Exaone4Config()
    assert not maybe_convert_to_mtp_config(config)
    assert config.model_type == "exaone4"


@pytest.mark.parametrize(
    ("drafter", "embed_name"),
    [
        # Names from the released checkpoints' safetensors indexes.
        ("ExaoneMoeMTP", "model.embed_tokens.weight"),
        ("Exaone4_5_MTP", "model.language_model.embed_tokens.weight"),
    ],
)
def test_mtp_drafter_selects_its_weights(drafter, embed_name):
    import vllm.models.exaone as exaone

    names = [
        embed_name,
        "lm_head.weight",
        "mtp.fc.weight",
        "mtp.fc.weight_scale",
        "mtp.layers.0.self_attn.q_proj.weight",
        # Target tensors the drafter must skip.
        "model.layers.0.self_attn.q_proj.weight",
        "model.norm.weight",
        "model.visual.blocks.0.attn.qkv.weight",
    ]
    selected = getattr(exaone, drafter)._select_mtp_weights(
        (name, None) for name in names
    )
    assert [name for name, _ in selected] == [
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.fc.weight",
        "model.fc.weight_scale",
        "model.layers.0.self_attn.q_proj.weight",
    ]
