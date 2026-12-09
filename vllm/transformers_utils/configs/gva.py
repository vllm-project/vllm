# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for decoder-only models with Grouped Value Attention (GVA)."""

from transformers.configuration_utils import PreTrainedConfig


class GVAConfig(PreTrainedConfig):
    """GVA attention, per layer and token:

    q_proj       hidden -> H * (d_n + d_r)   per head: [q_nope (d_n) | q_rope (d_r)]
    v_proj       hidden -> G * d_h           the cached values, one per value group
    k_rope_proj  hidden -> d_r               the cached RoPE key, shared by all heads
    key_synth    [H, d_h, d_n]               key of head h: [v_g @ key_synth[h], k_rope]
                                             with g = h // (H // G)
    o_proj       H * d_h -> hidden

    The KV cache holds G * d_h + d_r numbers per token per layer.
    """

    model_type = "gva"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=49152,
        hidden_size=1024,
        intermediate_size=3144,
        num_hidden_layers=24,
        num_attention_heads=16,
        num_value_groups=4,
        value_head_dim=64,
        qk_nope_head_dim=64,
        qk_rope_head_dim=16,
        softmax_scale=None,  # None: (qk_nope_head_dim + qk_rope_head_dim) ** -0.5
        rope_theta=1e6,
        rope_inv_freq=None,  # None: standard RoPE; else per layer d_r / 2 frequencies
        rms_norm_eps=1e-6,
        hidden_act="silu",
        max_position_embeddings=32768,
        attention_bias=False,  # bias on q_proj, v_proj, k_rope_proj
        o_proj_bias=False,
        mlp_bias=False,
        use_qk_norm=False,  # RMSNorm on q_nope and q_rope of each head
        tie_word_embeddings=True,
        initializer_range=0.02,
        **kwargs,
    ):
        assert num_attention_heads % num_value_groups == 0
        assert qk_rope_head_dim % 2 == 0
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_value_groups = num_value_groups
        self.value_head_dim = value_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.softmax_scale = softmax_scale
        self.rope_theta = rope_theta
        self.rope_inv_freq = rope_inv_freq
        self.rms_norm_eps = rms_norm_eps
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.attention_bias = attention_bias
        self.o_proj_bias = o_proj_bias
        self.mlp_bias = mlp_bias
        self.use_qk_norm = use_qk_norm
        self.initializer_range = initializer_range
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
