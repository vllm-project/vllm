# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import DeepseekV3Config


class K3DFlash2Config(DeepseekV3Config):
    """Configuration for a dense MLA DFlash2 draft model of a Kimi K3 target.

    The published checkpoint says ``model_type: qwen3``; its MLA fields only fit a
    DeepSeek-style config, so the serving copy names this model_type instead.
    """

    model_type = "k3_dflash2"
    has_no_defaults_at_init = True

    def __init__(self, rope_theta: float = 50000.0, **kwargs) -> None:
        # Dense draft: zero DeepseekV3Config's MoE defaults.
        kwargs.setdefault("n_routed_experts", 0)
        kwargs.setdefault("n_shared_experts", 0)
        kwargs.setdefault("num_experts_per_tok", 0)

        rope_parameters = dict(kwargs.get("rope_parameters") or {})
        rope_parameters.setdefault("rope_type", "default")
        rope_parameters.setdefault("rope_theta", rope_theta)
        kwargs["rope_parameters"] = rope_parameters

        kwargs.setdefault("is_causal", True)
        super().__init__(**kwargs)

        dflash_config = getattr(self, "dflash_config", None) or {}
        if dflash_config.get("attention_mode") != "mla":
            raise ValueError(
                "K3DFlash2Config requires dflash_config.attention_mode=mla."
            )
        if not dflash_config.get("target_layer_ids"):
            raise ValueError("K3DFlash2Config requires dflash_config.target_layer_ids.")
        if not self.is_causal:
            raise ValueError("K3 DFlash2 requires causal draft attention.")
        if self.q_lora_rank is None:
            raise ValueError("K3DFlash2Config does not support q_lora_rank=None.")
        if getattr(self, "sliding_window", None):
            raise ValueError("Move sliding_window to dflash_config.swa_window_size.")
