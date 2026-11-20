# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cosmos4 text configuration: the fields of ``Cosmos4TextConfig`` in imaginaire4 MR !16745."""

from typing import Any

from transformers.configuration_utils import PretrainedConfig


class Cosmos4TextConfig(PretrainedConfig):
    model_type = "cosmos4_text"

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 2048,
        intermediate_size: int = 6912,
        num_hidden_layers: int = 48,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 4,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 32768,
        rms_norm_eps: float = 1e-6,
        tie_word_embeddings: bool = False,
        attention_bias: bool = False,
        use_qk_norm: bool = True,
        sliding_window: int = 512,
        full_attention_interval: int = 6,
        layer_types: list[str] | None = None,
        rope_theta: float = 10000.0,
        rope_scaling: dict[str, Any] | None = None,
        full_attention_rope: bool = False,
        use_attention_sinks: bool = True,
        mlp_only_layers: list[int] | None = None,
        moe_intermediate_size: int = 768,
        moe_latent_size: int = 1024,
        use_latent_norm: bool = True,
        num_experts: int = 512,
        num_experts_per_tok: int = 16,
        num_shared_experts: int = 1,
        shared_expert_intermediate_size: int = 768,
        scoring_func: str = "sigmoid",
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 2.5,
        router_bias_for_selection_only: bool = True,
        bos_token_id: int | None = 151643,
        eos_token_id: int | list[int] | None = 151643,
        pad_token_id: int | None = None,
        **kwargs: Any,
    ) -> None:
        if layer_types is None:
            layer_types = [
                "full_attention" if (index + 1) % full_attention_interval == 0 else "sliding_attention"
                for index in range(num_hidden_layers)
            ]
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.attention_bias = attention_bias
        self.use_qk_norm = use_qk_norm
        self.sliding_window = sliding_window
        self.full_attention_interval = full_attention_interval
        self.layer_types = list(layer_types)
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.full_attention_rope = full_attention_rope
        self.use_attention_sinks = use_attention_sinks
        self.mlp_only_layers = [0] if mlp_only_layers is None else list(mlp_only_layers)
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.use_latent_norm = use_latent_norm
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_shared_experts = num_shared_experts
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.scoring_func = scoring_func
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor
        self.router_bias_for_selection_only = router_bias_for_selection_only
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
