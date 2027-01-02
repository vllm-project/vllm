# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.models.deepseek_v41.common import rope
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config


def test_normalized_rope_parameters_supply_theta(monkeypatch):
    config = DeepseekV41Config(
        text_config={
            "rope_parameters": {
                "rope_type": "deepseek_yarn",
                "rope_theta": 10000,
                "factor": 16,
                "original_max_position_embeddings": 65536,
            },
        }
    )
    captured = {}

    def get_rope(head_dim, *, max_position, rope_parameters, is_neox_style):
        captured.update(rope_parameters)
        return head_dim

    monkeypatch.setattr(rope, "get_rope", get_rope)

    assert (
        rope.build_deepseek_v4_rope(
            config,
            head_dim=64,
            rope_head_dim=64,
            max_position_embeddings=512,
            compress_ratio=0,
        )
        == 64
    )
    assert captured["rope_theta"] == 10000
