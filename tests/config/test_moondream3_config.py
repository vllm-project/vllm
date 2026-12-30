# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.transformers_utils.configs.moondream3 import Moondream3Config


def test_moondream3_saved_config_preserves_text_and_vision(tmp_path):
    config = Moondream3Config(
        config={"text": {"dim": 1024, "moe": {"n_experts": 16}}},
    )
    config.vision_config.max_crops = 4
    config.save_pretrained(tmp_path)

    restored = Moondream3Config.from_pretrained(tmp_path)
    assert restored.hidden_size == restored.get_text_config().dim == 1024
    assert restored.text_config.moe_num_experts == 16
    assert restored.vision_config.max_crops == 4
