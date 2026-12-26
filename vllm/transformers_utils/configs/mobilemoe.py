# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native config for the MobileMoE model (model_type="mobilemoe").

MobileMoE checkpoints ship their configuration as remote code, so vLLM
defines the config class here to load them without trust_remote_code.
Field names follow the checkpoint config.json.
"""

from transformers import PreTrainedConfig


class MobileMoEConfig(PreTrainedConfig):
    model_type = "mobilemoe"
    keys_to_ignore_at_inference = ["past_key_values"]

    # Defaults follow the MobileMoE-S checkpoint config.
    def __init__(
        self,
        vocab_size: int = 128256,
        hidden_size: int = 768,
        intermediate_size: int = 384,
        intermediate_size_mlp: int = 1536,
        num_hidden_layers: int = 20,
        num_attention_heads: int = 12,
        num_key_value_heads: int | None = 4,
        head_dim: int | None = 64,
        hidden_act: str = "silu",
        max_position_embeddings: int = 8192,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-5,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        bos_token_id: int | None = 128000,
        eos_token_id: int | list[int] | None = None,
        tie_word_embeddings: bool = True,
        rope_theta: float = 500000.0,
        rope_scaling: dict | None = None,
        rope_parameters: dict | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        num_experts_per_tok: int = 4,
        num_local_experts: int = 60,
        interleave_moe_layer_step: int = 1,
        use_qk_norm: bool = True,
        attn_temperature_tuning: bool = False,
        no_rope_layers: list[int] | None = None,
        layer_types: list[str] | None = None,
        routed_scaling_factor: float = 2.5,
        norm_topk_prob: bool = True,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.intermediate_size_mlp = intermediate_size_mlp
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = (
            num_attention_heads if num_key_value_heads is None else num_key_value_heads
        )
        self.head_dim = (
            head_dim if head_dim is not None else hidden_size // num_attention_heads
        )
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.num_experts_per_tok = num_experts_per_tok
        self.num_local_experts = num_local_experts
        self.interleave_moe_layer_step = interleave_moe_layer_step
        self.use_qk_norm = use_qk_norm
        self.attn_temperature_tuning = attn_temperature_tuning
        self.no_rope_layers = (
            [1] * num_hidden_layers if no_rope_layers is None else no_rope_layers
        )
        self.layer_types = (
            ["full_attention"] * num_hidden_layers
            if layer_types is None
            else layer_types
        )
        self.routed_scaling_factor = routed_scaling_factor
        self.norm_topk_prob = norm_topk_prob

        # Normalize legacy rope_theta/rope_scaling checkpoint fields into
        # the rope_parameters dict vLLM's rotary embedding factory expects.
        if rope_parameters is None:
            rope_parameters = dict(rope_scaling or {})
            rope_parameters.setdefault("rope_type", "default")
            rope_parameters["rope_theta"] = rope_theta
        self.rope_theta = rope_parameters.get("rope_theta", rope_theta)
        self.rope_scaling = rope_scaling

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            rope_parameters=rope_parameters,
            **kwargs,
        )
        # PreTrainedConfig may rewrite rope_parameters during validation;
        # keep the normalized dict as the source of truth.
        self.rope_parameters = rope_parameters
