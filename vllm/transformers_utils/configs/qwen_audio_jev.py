# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for Qwen-Audio-Jev audio decision models.

Mirrors `configuration_jev.py` of the `FunAudioLLM/Qwen-Audio-3.1-Jev`
checkpoints (MIT), so they load without `trust_remote_code`. The base variant
has a Qwen3.5-MoE backbone and a FSMN-attention audio encoder; the tiny variant
has a dense Qwen3.5 backbone and a Qwen3-style audio encoder.

Remove this shim once a released Transformers ships `qwen_audio_jev`
(huggingface/transformers#51546).
"""

from typing import Any

from transformers import PreTrainedConfig
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeTextConfig,
)

# The audio encoder defaults of each variant, as in the reference config.
BASE_AUDIO_CONFIG: dict[str, Any] = {
    "input_size": 128,
    "encoder_dim": 1280,
    "attention_heads": 20,
    "num_blocks": 32,
    "kernel_size": 31,
    "rope_theta": 10000.0,
    "adaptor_downsample_rate": 2,
    "adaptor_num_layers": 2,
    "adaptor_ffn_dim": 2048,
    "adaptor_attention_heads": 8,
    "window_size": 6000,
    "bin_threshold": 200,
    "max_windows_per_batch": 48,
}
TINY_AUDIO_CONFIG: dict[str, Any] = {
    "encoder_dim": 1536,
    "conv_dim": 1280,
    "attention_heads": 16,
    "kv_heads": 8,
    "head_dim": 128,
    "num_blocks": 5,
    "intermediate_size": 4608,
    "block_causal_size": 4,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "adaptor_downsample_rate": 4,
    "adaptor_num_layers": 0,
}


class QwenAudioJevConfig(PreTrainedConfig):
    model_type = "qwen_audio_jev"
    sub_configs = {"text_config": Qwen3_5MoeTextConfig}

    def __init__(
        self,
        text_config: dict | PreTrainedConfig | None = None,
        audio_config: dict | None = None,
        max_choice_options: int = 64,
        max_score_levels: int = 10,
        variant: str = "base",
        **kwargs,
    ):
        kwargs.pop("tie_word_embeddings", None)
        super().__init__(tie_word_embeddings=False, **kwargs)
        if variant not in ("base", "tiny"):
            raise ValueError(f"unsupported Qwen-Audio-Jev variant {variant!r}")
        self.variant = variant

        text_class = Qwen3_5MoeTextConfig if variant == "base" else Qwen3_5TextConfig
        if isinstance(text_config, PreTrainedConfig):
            self.text_config = text_config
        else:
            self.text_config = text_class(**(text_config or {}))

        self.audio_config = {
            **BASE_AUDIO_CONFIG,
            **(TINY_AUDIO_CONFIG if variant == "tiny" else {}),
            **(audio_config or {}),
        }
        if not 2 <= max_choice_options <= 64 or not 2 <= max_score_levels <= 10:
            raise ValueError("unsupported Qwen-Audio-Jev decision head dimensions")
        self.max_choice_options = max_choice_options
        self.max_score_levels = max_score_levels
        self.hidden_size = self.text_config.hidden_size

    @property
    def num_decision_logits(self) -> int:
        """The rows of the stacked choice, noul and score heads."""
        return self.max_choice_options + 1 + self.max_score_levels
