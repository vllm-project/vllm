# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import BailingHybridConfig

from vllm.config import DeviceConfig, ModelConfig, VllmConfig
from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3ForCausalLM


def test_kda_state_uses_checkpoint_head_dim_with_native_config(tmp_path):
    BailingHybridConfig(
        architectures=["BailingMoeV3ForCausalLM"],
        head_dim=128,
        qk_rope_head_dim=64,
        num_attention_heads=16,
    ).save_pretrained(tmp_path)
    vllm_config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), skip_tokenizer_init=True),
        device_config=DeviceConfig("cpu"),
    )

    shapes = BailingMoeV3ForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    assert shapes == ((3, 3 * 16 * 128), (16, 128, 128))
