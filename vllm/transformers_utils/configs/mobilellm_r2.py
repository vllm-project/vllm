# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native config for the MobileLLM-R2 model (model_type="mobilellm_r2").

MobileLLM-R2 checkpoints ship their configuration as remote code, so
vLLM defines the config class here. Field names follow the checkpoint
config.json, including its nonstandard feature flags.
"""

from transformers import PreTrainedConfig


class MobileLLMR2Config(PreTrainedConfig):
    model_type = "mobilellm_r2"
    keys_to_ignore_at_inference = ["past_key_values"]

    # Defaults follow the MobileLLM-R2-2.5B checkpoint config.
    def __init__(
        self,
        vocab_size: int = 202048,
        hidden_size: int = 2048,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: int | None = 8,
        head_dim: int | None = 64,
        max_position_embeddings: int = 32768,
        rms_norm_eps: float = 1e-5,
        norm_eps: float | None = None,
        hidden_dim: int | None = None,
        use_cache: bool = True,
        pad_token_id: int | None = 200018,
        bos_token_id: int | None = 200000,
        eos_token_id: int | list[int] | None = None,
        tie_word_embeddings: bool = True,
        rope_theta: float = 10000000.0,
        rope_parameters: dict | None = None,
        use_rope: bool = True,
        use_qk_norm: bool = True,
        every_n_layers_nope: int | None = None,
        nope_no_qk_norm: bool = True,
        use_residual_gate: bool = True,
        residual_gate_temperature: float = 0.3,
        residual_gate_eps: float = 0.001,
        use_attn_o_gate: bool = True,
        use_attn_o_norm: bool = True,
        use_ffn_learnable_scales: bool = True,
        normalize_tok_embeddings: bool = True,
        norm_zero_centered_gamma: bool = True,
        post_norm_affine: bool = False,
        post_norm_eps: float = 1e-5,
        output_norm_gain_center: float = 0.0,
        output_soft_cap_temp: float = 20.0,
        output_multiplier: float = 1.0,
        scale_query_base: float = 43.7840518911,
        ffn_dim_multiplier: float = 4.0,
        multiple_of: int = 2048,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = (
            num_attention_heads if num_key_value_heads is None else num_key_value_heads
        )
        self.head_dim = (
            head_dim if head_dim is not None else hidden_size // num_attention_heads
        )
        self.max_position_embeddings = max_position_embeddings
        # The checkpoint spells the norm epsilon norm_eps.
        self.norm_eps = rms_norm_eps if norm_eps is None else norm_eps
        self.rms_norm_eps = self.norm_eps
        self.hidden_dim = hidden_dim
        self.use_cache = use_cache
        self.use_rope = use_rope
        self.use_qk_norm = use_qk_norm
        self.every_n_layers_nope = every_n_layers_nope
        self.nope_no_qk_norm = nope_no_qk_norm
        self.use_residual_gate = use_residual_gate
        self.residual_gate_temperature = residual_gate_temperature
        self.residual_gate_eps = residual_gate_eps
        self.use_attn_o_gate = use_attn_o_gate
        self.use_attn_o_norm = use_attn_o_norm
        self.use_ffn_learnable_scales = use_ffn_learnable_scales
        self.normalize_tok_embeddings = normalize_tok_embeddings
        self.norm_zero_centered_gamma = norm_zero_centered_gamma
        self.post_norm_affine = post_norm_affine
        self.post_norm_eps = post_norm_eps
        self.output_norm_gain_center = output_norm_gain_center
        self.output_soft_cap_temp = output_soft_cap_temp
        self.output_multiplier = output_multiplier
        self.scale_query_base = scale_query_base
        self.ffn_dim_multiplier = ffn_dim_multiplier
        self.multiple_of = multiple_of
        self.rope_theta = rope_theta
        if rope_parameters is None:
            rope_parameters = {"rope_type": "default", "rope_theta": rope_theta}

        # Checkpoint aliases (dim, n_layers, ...) arrive via kwargs and
        # are stored by the base class; the standard names above win.
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            rope_parameters=rope_parameters,
            **kwargs,
        )
        self.rope_parameters = rope_parameters

    @property
    def ffn_hidden_dim(self) -> int:
        if self.hidden_dim is not None:
            return self.hidden_dim
        h = int(self.ffn_dim_multiplier * self.hidden_size)
        return ((h + self.multiple_of - 1) // self.multiple_of) * self.multiple_of
