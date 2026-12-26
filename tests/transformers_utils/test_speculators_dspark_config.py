# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.transformers_utils.configs.speculators.base import SpeculatorsConfig

pytestmark = pytest.mark.skip_global_cleanup


def _make_dspark_config(architecture: str) -> dict:
    return {
        "speculators_model_type": "dspark",
        "architectures": [architecture],
        "sample_from_anchor": True,
        "use_aux_hidden_state": True,
        "draft_vocab_size": 32,
        "target_hidden_size": 16,
        "mask_token_id": 31,
        "markov_rank": 4,
        "markov_head_type": "vanilla",
        "block_size": 3,
        "aux_hidden_state_layer_ids": [2, 5],
        "transformer_layer_config": {
            "model_type": "qwen3",
            "hidden_size": 16,
        },
    }


def test_dspark_updater_preserves_qwen3_omni_contract() -> None:
    config = SpeculatorsConfig.extract_transformers_pre_trained_config(
        _make_dspark_config("Qwen3OmniDSparkModel")
    )

    assert config["architectures"] == ["Qwen3OmniDSparkModel"]
    assert config["sample_from_anchor"] is True
    assert config["dspark_bonus_anchor"] is False
    assert config["use_aux_hidden_state"] is True
    assert config["target_layer_ids"] == [1, 4]


def test_dspark_updater_keeps_legacy_qwen3_checkpoint_loadable() -> None:
    config = SpeculatorsConfig.extract_transformers_pre_trained_config(
        _make_dspark_config("DSparkSpeculator")
    )

    assert config["architectures"] == ["Qwen3DSparkModel"]


def test_dspark_updater_maps_bonus_anchor_semantics() -> None:
    outer_config = _make_dspark_config("Qwen3DSparkModel")
    outer_config["sample_from_anchor"] = False

    config = SpeculatorsConfig.extract_transformers_pre_trained_config(outer_config)

    assert config["sample_from_anchor"] is False
    assert config["dspark_bonus_anchor"] is True


def _make_hspec_config() -> dict:
    checkpoint = _make_dspark_config("MambaAttnHybridSpeculator")
    checkpoint.update(
        speculators_model_type="mamba_attn_hybrid",
        latent_fusion_layer_ids=[1, 2, 5],
        attn_kv_layer_ids=[2, 5],
        block_pattern=["mamba", "attention", "attention"],
        mamba_num_heads=4,
        mamba_head_dim=4,
        mamba_d_state=2,
        mamba_n_groups=1,
        mamba_conv_kernel=4,
        sample_from_anchor=False,
    )

    return checkpoint


def test_hspec_keeps_seed_layers_separate_from_kv_layers() -> None:
    checkpoint = _make_hspec_config()
    config = SpeculatorsConfig.extract_transformers_pre_trained_config(checkpoint)

    assert config["architectures"] == ["MambaAttnHybridDraftModel"]
    assert config["eagle_aux_hidden_state_layer_ids"] == [1, 2, 5]
    assert config["attn_kv_layer_ids"] == [2, 5]
    assert config["sample_from_anchor"] is False
    assert config["block_size"] == 3

    assert "attn_rope" not in config


def test_hspec_keeps_draft_rope_in_attention_order() -> None:
    checkpoint = _make_hspec_config()
    full = {"rope_type": "default", "rope_theta": 1e6}
    partial = {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25}
    checkpoint["transformer_layer_config"]["rope_parameters"] = full
    checkpoint["attn_rope"] = [
        {"rope_parameters": partial},
        {"rope_parameters": full},
    ]
    config = SpeculatorsConfig.extract_transformers_pre_trained_config(checkpoint)
    assert config["attn_rope"] == [partial, full]

    checkpoint["attn_rope"].pop()
    with pytest.raises(ValueError, match="one attn_rope entry"):
        SpeculatorsConfig.extract_transformers_pre_trained_config(checkpoint)
