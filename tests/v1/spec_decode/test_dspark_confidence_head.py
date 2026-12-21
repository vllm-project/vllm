# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from vllm.config import (
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.models.cohere_dspark import CohereDSparkModel
from vllm.models.muse_spark.amd.dspark import (
    MuseSparkDSparkForCausalLM as AmdMuseSparkDSparkForCausalLM,
)
from vllm.models.muse_spark.nvidia.dspark import (
    MuseSparkDSparkForCausalLM as NvidiaMuseSparkDSparkForCausalLM,
)


def _build_vllm_config(
    tmp_path: Path,
    target_cfg: dict[str, Any],
    draft_cfg: dict[str, Any],
    use_confidence_head: bool | None,
) -> VllmConfig:
    target_path, draft_path = tmp_path / "target", tmp_path / "draft"
    target_path.mkdir()
    draft_path.mkdir()
    (target_path / "config.json").write_text(json.dumps(target_cfg))
    (draft_path / "config.json").write_text(json.dumps(draft_cfg))
    spec = SpeculativeConfig(
        model=str(draft_path),
        method="dspark",
        num_speculative_tokens=2,
        use_confidence_head=use_confidence_head,
        target_model_config=ModelConfig(model=str(target_path), tokenizer_mode="skip"),
        target_parallel_config=ParallelConfig(),
    )
    return VllmConfig(model_config=spec.target_model_config, speculative_config=spec)


@pytest.mark.parametrize(
    "model_cls",
    [
        pytest.param(NvidiaMuseSparkDSparkForCausalLM, id="nvidia"),
        pytest.param(AmdMuseSparkDSparkForCausalLM, id="amd"),
    ],
)
@pytest.mark.parametrize("use_confidence_head", [False, None])
def test_muse_spark_dspark_confidence_head_weights(
    tmp_path: Path,
    dist_init,
    model_cls: type[torch.nn.Module],
    use_confidence_head: bool | None,
) -> None:
    """Skip confidence_head weights when use_confidence_head=False and load
    them when enabled."""
    target_cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": 128,
    }
    draft_cfg = {
        "model_type": "muse_spark_dspark",
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "vocab_size": 128,
        "mask_token_id": 127,
        "target_hidden_size": 64,
        "moe": {"is_enabled": False},
        "global_attn_cfg": [2048],
        "layer_types": ["sliding_attention"],
        "target_layer_ids": [1, 3],
        "num_target_layers": 2,
        "markov_rank": 8,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "dflash_config": {"causal": True, "target_layer_ids": [1, 3]},
    }
    vllm_config = _build_vllm_config(
        tmp_path, target_cfg, draft_cfg, use_confidence_head
    )
    with set_current_vllm_config(vllm_config):
        model = model_cls(vllm_config=vllm_config)

    conf_weight = torch.arange(72, dtype=torch.float32).reshape(1, 72) / 64
    conf_bias = torch.tensor([-0.5], dtype=torch.float32)
    weights = [
        ("fc.weight", torch.zeros_like(model.model.fc.weight)),
        ("lm_head.weight", torch.zeros_like(model.lm_head.weight)),
        ("d2t", torch.zeros(128, dtype=torch.long)),
        ("confidence_head.proj.weight", conf_weight),
        ("confidence_head.proj.bias", conf_bias),
    ]
    loaded = model.load_weights(weights)

    if use_confidence_head is False:
        assert model.model.confidence_head is None
        assert not any("confidence_head" in name for name in loaded)
    else:
        assert model.model.confidence_head is not None
        assert "model.confidence_head.proj.weight" in loaded
        assert "model.confidence_head.proj.bias" in loaded
        torch.testing.assert_close(
            model.model.confidence_head.proj.weight.data, conf_weight
        )
        torch.testing.assert_close(
            model.model.confidence_head.proj.bias.data, conf_bias
        )


@pytest.mark.parametrize("use_confidence_head", [False, None])
def test_cohere_dspark_confidence_head_weights(
    tmp_path: Path,
    dist_init,
    use_confidence_head: bool | None,
) -> None:
    """Skip confidence_head weights in CohereDSparkModel when
    use_confidence_head=False and load them when enabled."""
    target_cfg = {
        "model_type": "llama",
        "architectures": ["Cohere2MoeForCausalLM"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": 128,
    }
    draft_cfg = {
        "model_type": "cohere_dspark",
        "architectures": ["CohereDSparkModel"],
        "vocab_size": 128,
        "draft_vocab_size": 64,
        "hidden_size": 64,
        "target_hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_hidden_layers": 1,
        "layer_types": ["sliding_attention"],
        "sliding_window": 256,
        "target_layer_ids": [1, 3],
        "mask_token_id": 127,
        "block_size": 4,
        "markov_head_type": "rnn",
        "markov_rank": 8,
        "rope_theta": 500000.0,
        "rope_style": "interleave",
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
    }
    vllm_config = _build_vllm_config(
        tmp_path, target_cfg, draft_cfg, use_confidence_head
    )
    with set_current_vllm_config(vllm_config):
        model = CohereDSparkModel(vllm_config=vllm_config)

    conf_weight = torch.arange(72, dtype=torch.float32).reshape(1, 72) / 64
    conf_bias = torch.tensor([0.25], dtype=torch.float32)
    weights = [
        ("lm_head.weight", torch.zeros_like(model.lm_head.weight)),
        ("d2t", torch.zeros(64, dtype=torch.int64)),
        (
            "markov_head.joint_proj.weight",
            torch.zeros_like(model.model.markov_head.joint_proj.weight),
        ),
        (
            "markov_head.joint_proj.bias",
            torch.zeros_like(model.model.markov_head.joint_proj.bias),
        ),
        (
            "markov_head.markov_w1.weight",
            torch.zeros_like(model.model.markov_head.markov_w1.weight),
        ),
        (
            "markov_head.markov_w2.weight",
            torch.zeros_like(model.model.markov_head.markov_w2.weight),
        ),
        ("confidence_head.proj.weight", conf_weight),
        ("confidence_head.proj.bias", conf_bias),
    ]
    loaded = model.load_weights(weights)

    if use_confidence_head is False:
        assert model.model.confidence_head is None
        assert not any("confidence_head" in name for name in loaded)
    else:
        assert model.model.confidence_head is not None
        assert "model.confidence_head.proj.weight" in loaded
        assert "model.confidence_head.proj.bias" in loaded
        torch.testing.assert_close(
            model.model.confidence_head.proj.weight.data, conf_weight
        )
        torch.testing.assert_close(
            model.model.confidence_head.proj.bias.data, conf_bias
        )
